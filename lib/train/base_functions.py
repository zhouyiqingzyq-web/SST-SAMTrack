import torch
from torch.utils.data.distributed import DistributedSampler
# datasets related
from lib.train.dataset import Lasot, Got10k, MSCOCOSeq, ImagenetVID, TrackingNet, HSI3D
from lib.train.dataset.hsi3d_native import HSI3DNative
from lib.train.dataset.hsi_sequence_native import HSISequenceNative
from lib.train.dataset import Lasot_lmdb, Got10k_lmdb, MSCOCOSeq_lmdb, ImagenetVID_lmdb, TrackingNet_lmdb
from lib.train.data import sampler, opencv_loader, processing, LTRLoader
import lib.train.data.transforms as tfm
from lib.utils.misc import is_main_process


def update_settings(settings, cfg):
    if settings.script_name == 'sst_samtrack':
        settings.native_scale = cfg.DATA.NATIVE_SCALE
        settings.annotation_scale = cfg.DATA.ANNOTATION_SCALE
    settings.print_interval = cfg.TRAIN.PRINT_INTERVAL
    settings.search_area_factor = {'template': cfg.DATA.TEMPLATE.FACTOR,
                                   'search': cfg.DATA.SEARCH.FACTOR}
    settings.output_sz = {'template': cfg.DATA.TEMPLATE.SIZE,
                          'search': cfg.DATA.SEARCH.SIZE}
    settings.center_jitter_factor = {'template': cfg.DATA.TEMPLATE.CENTER_JITTER,
                                     'search': cfg.DATA.SEARCH.CENTER_JITTER}
    settings.scale_jitter_factor = {'template': cfg.DATA.TEMPLATE.SCALE_JITTER,
                                    'search': cfg.DATA.SEARCH.SCALE_JITTER}
    settings.grad_clip_norm = cfg.TRAIN.GRAD_CLIP_NORM
    settings.print_stats = None
    settings.batchsize = cfg.TRAIN.BATCH_SIZE
    settings.scheduler_type = cfg.TRAIN.SCHEDULER.TYPE


def names2datasets(name_list: list, settings, image_loader, split='train'):
    assert isinstance(name_list, list)
    datasets = []
    if settings.script_name == 'sst_samtrack':
        import os
        suffix = 'VAL' if split == 'val' else 'TRAIN'
        if name_list == ['HOT2020']:
            root = os.environ.get('SST_HOT2020_' + suffix)
            if split == 'val' and not root:
                root = os.environ.get('SST_HOT2020_TRAIN')
            if not root:
                raise ValueError('SST_HOT2020_' + suffix + ' must point to an IMEC16 split')
            return [HSI3DNative(root, split=split, image_loader=image_loader,
                                scale=settings.native_scale)]
        if name_list == ['IMEC25']:
            root = os.environ.get('SST_IMEC25_' + suffix)
            if split == 'val' and not root:
                root = os.environ.get('SST_IMEC25_TRAIN')
            if not root:
                raise ValueError('SST_IMEC25_' + suffix + ' must point to a vetted 25-band split')
            return [HSISequenceNative(root, bands=25, mosaic_cell=5, scale=settings.native_scale,
                                      annotation_scale=settings.annotation_scale)]
        if name_list == ['HSI15']:
            root = os.environ.get('SST_HSI15_' + suffix)
            if split == 'val' and not root:
                root = os.environ.get('SST_HSI15_TRAIN')
            if not root:
                raise ValueError('SST_HSI15_' + suffix + ' must point to a 15-band .npy split')
            return [HSISequenceNative(root, bands=15, mosaic_cell=None, scale=settings.native_scale,
                                      annotation_scale=settings.annotation_scale)]
        raise ValueError('native dataset list must be HOT2020, IMEC25 or HSI15')
    for name in name_list[:1]:
        datasets.append(HSI3D('', split='train', image_loader=image_loader))
    return datasets


def build_dataloaders(cfg, settings):
    # Data transform
    if settings.script_name == 'sst_samtrack':
        # Native radiometry cannot use the RGB grayscale/jitter/3-channel Normalize path.
        # All geometry remains in the original STARKProcessing below.
        transform_joint = tfm.Transform(tfm.RandomHorizontalFlip(probability=0.5))
        transform_train = tfm.Transform(tfm.ToTensor(),
                                        tfm.RandomHorizontalFlip_Norm(probability=0.5))
        transform_val = tfm.Transform(tfm.ToTensor())
    else:
        transform_joint = tfm.Transform(tfm.ToGrayscale(probability=0.05),
                                        tfm.RandomHorizontalFlip(probability=0.5))

        transform_train = tfm.Transform(tfm.ToTensorAndJitter(0.2),
                                        tfm.RandomHorizontalFlip_Norm(probability=0.5),
                                        tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD))

        transform_val = tfm.Transform(tfm.ToTensor(),
                                      tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD))

    # The tracking pairs processing module
    output_sz = settings.output_sz
    search_area_factor = settings.search_area_factor

    data_processing_train = processing.STARKProcessing(search_area_factor=search_area_factor,
                                                       output_sz=output_sz,
                                                       center_jitter_factor=settings.center_jitter_factor,
                                                       scale_jitter_factor=settings.scale_jitter_factor,
                                                       mode='sequence',
                                                       transform=transform_train,
                                                       joint_transform=transform_joint,
                                                       settings=settings)

    data_processing_val = processing.STARKProcessing(search_area_factor=search_area_factor,
                                                     output_sz=output_sz,
                                                     center_jitter_factor=settings.center_jitter_factor,
                                                     scale_jitter_factor=settings.scale_jitter_factor,
                                                     mode='sequence',
                                                     transform=transform_val,
                                                     joint_transform=transform_joint,
                                                     settings=settings)

    # Train sampler and loader
    settings.num_template = getattr(cfg.DATA.TEMPLATE, "NUMBER", 1)
    settings.num_search = getattr(cfg.DATA.SEARCH, "NUMBER", 1)
    sampler_mode = getattr(cfg.DATA, "SAMPLER_MODE", "causal")
    train_cls = getattr(cfg.TRAIN, "TRAIN_CLS", False)
    print("sampler_mode", sampler_mode)
    dataset_train = sampler.TrackingSampler(datasets=names2datasets(cfg.DATA.TRAIN.DATASETS_NAME, settings, opencv_loader, split='train'),
                                            p_datasets=cfg.DATA.TRAIN.DATASETS_RATIO,
                                            samples_per_epoch=cfg.DATA.TRAIN.SAMPLE_PER_EPOCH,
                                            max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL, num_search_frames=settings.num_search,
                                            num_template_frames=settings.num_template, processing=data_processing_train,
                                            frame_sample_mode=sampler_mode, train_cls=train_cls)
    if settings.script_name == 'sst_samtrack':
        import hashlib
        import json
        source = dataset_train.datasets
        if hasattr(source, 'sequences'):
            manifest = [(sequence.name, len(sequence.frames)) for sequence in source.sequences]
            data_root = source.root
        else:
            manifest = [(name, len(source.all_img_info_dic[name]['hsi']))
                        for name in source.sequence_list]
            data_root = source.HOTDataRootDir
        summary = {'root': str(data_root), 'sequences': manifest,
                   'bands': cfg.DATA.TRAIN.DATASETS_NAME,
                   'native_scale': cfg.DATA.NATIVE_SCALE,
                   'annotation_scale': cfg.DATA.ANNOTATION_SCALE}
        settings.data_split_digest = hashlib.sha256(
            json.dumps(summary, sort_keys=True).encode('utf-8')).hexdigest()

    train_sampler = DistributedSampler(dataset_train) if settings.local_rank != -1 else None
    shuffle = False if settings.local_rank != -1 else True

    loader_train = LTRLoader('train', dataset_train, training=True, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=shuffle,
                             num_workers=cfg.TRAIN.NUM_WORKER, drop_last=True, stack_dim=1, sampler=train_sampler)

    # Validation samplers and loaders
    if settings.script_name == 'sst_samtrack':
        import os
        from pathlib import Path
        val_env = {'HOT2020': 'SST_HOT2020_VAL', 'IMEC25': 'SST_IMEC25_VAL',
                   'HSI15': 'SST_HSI15_VAL'}[cfg.DATA.VAL.DATASETS_NAME[0]]
        train_env = {'HOT2020': 'SST_HOT2020_TRAIN', 'IMEC25': 'SST_IMEC25_TRAIN',
                     'HSI15': 'SST_HSI15_TRAIN'}[cfg.DATA.TRAIN.DATASETS_NAME[0]]
        val_root = os.environ.get(val_env)
        train_root = os.environ.get(train_env)
        if val_root and train_root and Path(val_root).resolve() == Path(train_root).resolve():
            raise ValueError('validation split must differ from training split')
        test_env = {'HOT2020': 'SST_HOT2020_TEST', 'IMEC25': 'SST_IMEC25_TEST',
                    'HSI15': 'SST_HSI15_TEST'}[cfg.DATA.TRAIN.DATASETS_NAME[0]]
        test_root = os.environ.get(test_env)
        if test_root:
            resolved_test = Path(test_root).resolve()
            if train_root and Path(train_root).resolve() == resolved_test:
                raise ValueError('training split must differ from final test split')
            if val_root and Path(val_root).resolve() == resolved_test:
                raise ValueError('validation split must differ from final test split')
        settings.has_independent_validation = bool(val_root)
        settings.validation_root = str(Path(val_root).resolve()) if val_root else None
    dataset_val = sampler.TrackingSampler(datasets=names2datasets(cfg.DATA.VAL.DATASETS_NAME, settings, opencv_loader, split='val'),
                                          p_datasets=cfg.DATA.VAL.DATASETS_RATIO,
                                          samples_per_epoch=cfg.DATA.VAL.SAMPLE_PER_EPOCH,
                                          max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL, num_search_frames=settings.num_search,
                                          num_template_frames=settings.num_template, processing=data_processing_val,
                                          frame_sample_mode=sampler_mode, train_cls=train_cls)
    val_sampler = DistributedSampler(dataset_val) if settings.local_rank != -1 else None
    loader_val = LTRLoader('val', dataset_val, training=False, batch_size=cfg.TRAIN.BATCH_SIZE,
                           num_workers=cfg.TRAIN.NUM_WORKER, drop_last=True, stack_dim=1, sampler=val_sampler,
                           epoch_interval=cfg.TRAIN.VAL_EPOCH_INTERVAL)

    return loader_train, loader_val


def get_optimizer_scheduler(net, cfg):
    train_cls = getattr(cfg.TRAIN, "TRAIN_CLS", False)
    if train_cls:
        print("Only training classification head. Learnable parameters are shown below.")
        param_dicts = [
            {"params": [p for n, p in net.named_parameters() if "cls" in n and p.requires_grad]}
        ]

        for n, p in net.named_parameters():
            if "cls" not in n:
                p.requires_grad = False
            else:
                print(n)
    else:
        if cfg.MODEL.BACKBONE.TYPE.startswith('sam2.1_hiera'):
            pretrained = ('backbone.trunk.', 'backbone.neck.')
            def is_pretrained(name):
                return name.removeprefix('module.').startswith(pretrained)
            param_dicts = [
                {"params": [p for n, p in net.named_parameters()
                            if not is_pretrained(n) and p.requires_grad]},
                {"params": [p for n, p in net.named_parameters()
                            if is_pretrained(n) and p.requires_grad],
                 "lr": cfg.TRAIN.LR * cfg.TRAIN.BACKBONE_MULTIPLIER},
            ]
        else:
            param_dicts = [
                {"params": [p for n, p in net.named_parameters() if "backbone" not in n and p.requires_grad]},
                {"params": [p for n, p in net.named_parameters() if "backbone" in n and p.requires_grad],
                 "lr": cfg.TRAIN.LR * cfg.TRAIN.BACKBONE_MULTIPLIER},
            ]
        if is_main_process():
            print("Learnable parameters are shown below.")
            for n, p in net.named_parameters():
                if p.requires_grad:
                    print(n)

    trainable_ids = {id(p) for p in net.parameters() if p.requires_grad}
    grouped_ids = [id(p) for group in param_dicts for p in group["params"]]
    if len(grouped_ids) != len(set(grouped_ids)) or set(grouped_ids) != trainable_ids:
        raise RuntimeError("optimizer parameter groups do not cover trainable parameters exactly once")

    if cfg.TRAIN.OPTIMIZER == "ADAMW":
        optimizer = torch.optim.AdamW(param_dicts, lr=cfg.TRAIN.LR,
                                      weight_decay=cfg.TRAIN.WEIGHT_DECAY)
    else:
        raise ValueError("Unsupported Optimizer")
    if cfg.TRAIN.SCHEDULER.TYPE == 'step':
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg.TRAIN.LR_DROP_EPOCH)
    elif cfg.TRAIN.SCHEDULER.TYPE == "Mstep":
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                            milestones=cfg.TRAIN.SCHEDULER.MILESTONES,
                                                            gamma=cfg.TRAIN.SCHEDULER.GAMMA)
    else:
        raise ValueError("Unsupported scheduler")
    return optimizer, lr_scheduler
