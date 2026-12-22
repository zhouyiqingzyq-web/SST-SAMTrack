import torch
from torch.utils.data.distributed import DistributedSampler
# datasets related
from lib.train.dataset import Lasot, Got10k, MSCOCOSeq, ImagenetVID, TrackingNet, HSI3D
from lib.train.dataset.hsi3d_native import HSI3DNative
from lib.train.dataset.hsi_sequence_native import HSISequenceNative
from lib.train.dataset.hot2023_native import HOT2023Native
from lib.train.dataset import Lasot_lmdb, Got10k_lmdb, MSCOCOSeq_lmdb, ImagenetVID_lmdb, TrackingNet_lmdb
from lib.train.data import sampler, opencv_loader, processing, LTRLoader
import lib.train.data.transforms as tfm
from lib.utils.misc import is_main_process


def update_settings(settings, cfg):
    if settings.script_name == 'sst_samtrack':
        settings.native_scale = cfg.DATA.NATIVE_SCALE
        settings.annotation_scale = cfg.DATA.ANNOTATION_SCALE
        settings.v04_enabled = bool(cfg.MODEL.V04.ENABLED)
        settings.v04_manifest = cfg.DATA.V04_MANIFEST
        settings.v05_enabled = bool(cfg.MODEL.V05.ENABLED)
        settings.v051_enabled = bool(cfg.MODEL.V051.ENABLED)
        settings.v052_enabled = bool(cfg.MODEL.V052.ENABLED)
        settings.v06_enabled = bool(cfg.MODEL.V06.ENABLED)
        settings.v061_enabled = bool(cfg.MODEL.V061.ENABLED)
        settings.v07_enabled = bool(cfg.MODEL.V07.ENABLED)
        settings.v05_manifest = cfg.DATA.V05_MANIFEST
        settings.v051_manifest = cfg.DATA.V051_MANIFEST
        settings.v07_manifest = cfg.DATA.V07_MANIFEST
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
        if getattr(settings, 'v051_enabled', False) and settings.data_protocol == 'v051_internal_development':
            import json
            from pathlib import Path
            if split != 'train':
                raise ValueError('v0.5.1 development loader uses training sequences only')
            manifest = json.loads(Path(settings.v051_manifest).read_text())
            root = Path(os.environ.get('SST_HOT2023_TRAIN_ROOT') or manifest['root']).resolve(strict=True)
            if root.name != 'training' or manifest['protocol'] != 'v051_internal_development':
                raise ValueError('v0.5.1 development manifest must describe official training root')
            if root == Path(manifest['validation_root']).resolve():
                raise ValueError('v0.5.1 development and official validation roots overlap')
            expected = ['HOT2023_RedNIR', 'HOT2023_VIS', 'HOT2023_NIR']
            if name_list != expected:
                raise ValueError('v0.5.1 development requires all three HOT2023 domains')
            result = []
            train_names_all, development_names_all = set(), set()
            for name in expected:
                domain = name.removeprefix('HOT2023_')
                entry = manifest['domains'][domain]
                available = {p.name for p in (root / ('HSI-' + domain)).iterdir()
                             if p.is_dir()}
                train_names, development_names = set(entry['train']), set(entry['development'])
                if (not development_names or train_names & development_names or
                        train_names | development_names != available):
                    raise ValueError('v0.5.1 internal partition is incomplete')
                train_names_all.update(train_names)
                development_names_all.update(development_names)
                result.append(HOT2023Native(root / ('HSI-' + domain), domain,
                                            entry['train'], settings.native_scale))
            if train_names_all & development_names_all:
                raise ValueError('same-name cross-domain development leakage')
            return result
        if getattr(settings, 'v07_enabled', False) and settings.data_protocol == 'internal_development':
            import json
            from pathlib import Path
            if split != 'train':
                raise ValueError('v0.7 development loader uses training sequences only')
            manifest = json.loads(Path(settings.v07_manifest).read_text())
            root = Path(os.environ.get('SST_HOT2023_TRAIN_ROOT') or manifest['root']).resolve(strict=True)
            if root.name != 'training' or manifest['protocol'] != 'internal_development':
                raise ValueError('v0.7 development manifest must describe official training root')
            if root == Path(manifest['validation_root']).resolve():
                raise ValueError('v0.7 development and official validation roots overlap')
            expected = ['HOT2023_RedNIR', 'HOT2023_VIS', 'HOT2023_NIR']
            if name_list != expected:
                raise ValueError('v0.7 development requires all three HOT2023 domains')
            result = []
            for name in expected:
                domain = name.removeprefix('HOT2023_')
                entry = manifest['domains'][domain]
                available = {p.name for p in (root / ('HSI-' + domain)).iterdir() if p.is_dir()}
                train_names, dev_names = set(entry['train']), set(entry['development'])
                if train_names & dev_names or train_names | dev_names != available:
                    raise ValueError('v0.7 train/development partition does not cover official training')
                result.append(HOT2023Native(root / ('HSI-' + domain), domain,
                                            entry['train'], settings.native_scale))
            return result
        if (getattr(settings, 'v05_enabled', False) or getattr(settings, 'v051_enabled', False) or getattr(settings, 'v052_enabled', False) or getattr(settings, 'v06_enabled', False) or
                getattr(settings, 'v061_enabled', False) or getattr(settings, 'v07_enabled', False)):
            import json
            from pathlib import Path
            if split != 'train' or settings.data_protocol != 'official_full_train':
                raise ValueError('v0.5 accepts only official HOT2023 training in the train loader')
            manifest = json.loads(Path(settings.v05_manifest).read_text())
            root = Path(os.environ.get('SST_HOT2023_TRAIN_ROOT') or manifest['root']).resolve(strict=True)
            if root.name != 'training' or manifest['protocol'] != 'official_full_train':
                raise ValueError('v0.5 manifest must describe official training')
            if root == Path(manifest['validation_root']).resolve() or manifest['train_sequence_count'] != 109:
                raise ValueError('v0.5 full training manifest root/count mismatch')
            expected = ['HOT2023_RedNIR', 'HOT2023_VIS', 'HOT2023_NIR']
            if name_list != expected:
                raise ValueError('v0.5 requires all three HOT2023 training domains')
            for name in expected:
                domain = name.removeprefix('HOT2023_')
                directory = root / ('HSI-' + domain)
                actual = {p.name for p in directory.iterdir() if p.is_dir()}
                selected = set(manifest['domains'][domain]['sequences'])
                if actual != selected:
                    raise ValueError('v0.5 manifest excludes or invents training sequences: ' + domain)
            return [HOT2023Native(root / ('HSI-' + name.removeprefix('HOT2023_')),
                                  name.removeprefix('HOT2023_'),
                                  manifest['domains'][name.removeprefix('HOT2023_')]['sequences'],
                                  settings.native_scale) for name in expected]
        if getattr(settings, 'v04_enabled', False) and any(
                name.startswith('HOT2023_') for name in name_list):
            import json
            from pathlib import Path
            if not settings.v04_manifest:
                raise ValueError('v0.4 HOT2023 requires DATA.V04_MANIFEST')
            manifest = json.loads(Path(settings.v04_manifest).read_text())
            training_root = Path(manifest['root']).resolve(strict=True)
            if training_root.name != 'training':
                raise ValueError('HOT2023 manifest must use the official training directory')
            result = []
            for name in name_list:
                domain = name.removeprefix('HOT2023_')
                if domain not in ('RedNIR', 'VIS', 'NIR'):
                    raise ValueError('unknown HOT2023 domain: ' + name)
                names = manifest['domains'][domain][split]
                result.append(HOT2023Native(training_root / ('HSI-' + domain),
                                            domain, names, settings.native_scale))
            return result
        suffix = 'VAL' if split == 'val' else 'TRAIN'
        if name_list == ['HOT2020']:
            root = os.environ.get('SST_HOT2020_' + suffix)
            if split == 'val' and not root:
                root = os.environ.get('SST_HOT2020_TRAIN')
            if not root:
                raise ValueError('SST_HOT2020_' + suffix + ' must point to an IMEC16 split')
            dataset = HSI3DNative(root, split=split, image_loader=image_loader,
                                  scale=settings.native_scale)
            if getattr(settings, 'v04_enabled', False):
                dataset.domain_id, dataset.bands = 1, 16
            return [dataset]
        if name_list == ['IMEC25']:
            root = os.environ.get('SST_IMEC25_' + suffix)
            if split == 'val' and not root:
                root = os.environ.get('SST_IMEC25_TRAIN')
            if not root:
                raise ValueError('SST_IMEC25_' + suffix + ' must point to a vetted 25-band split')
            dataset = HSISequenceNative(root, bands=25, mosaic_cell=5, scale=settings.native_scale,
                                        annotation_scale=settings.annotation_scale)
            if getattr(settings, 'v04_enabled', False):
                dataset.domain_id = 2
            return [dataset]
        if name_list == ['HSI15']:
            root = os.environ.get('SST_HSI15_' + suffix)
            if split == 'val' and not root:
                root = os.environ.get('SST_HSI15_TRAIN')
            if not root:
                raise ValueError('SST_HSI15_' + suffix + ' must point to a 15-band .npy split')
            dataset = HSISequenceNative(root, bands=15, mosaic_cell=None, scale=settings.native_scale,
                                        annotation_scale=settings.annotation_scale)
            if getattr(settings, 'v04_enabled', False):
                dataset.domain_id = 0
            return [dataset]
        raise ValueError('native dataset list must be HOT2020, IMEC25 or HSI15')
    for name in name_list[:1]:
        datasets.append(HSI3D('', split='train', image_loader=image_loader))
    return datasets


def build_dataloaders(cfg, settings):
    if settings.script_name == 'sst_samtrack' and cfg.TRAIN.TRAIN_ONLY:
        allowed_protocols = (('official_full_train', 'internal_development')
                             if getattr(settings, 'v07_enabled', False) else
                             ('official_full_train', 'v051_internal_development')
                             if getattr(settings, 'v051_enabled', False) else
                             ('official_full_train',))
        versioned = any(getattr(settings, name, False) for name in
                        ('v04_enabled', 'v05_enabled', 'v051_enabled', 'v052_enabled', 'v06_enabled', 'v061_enabled', 'v07_enabled'))
        if cfg.DATA.PROTOCOL not in allowed_protocols or not versioned:
            raise ValueError('versioned HOT2023 training protocol mismatch')
        settings.data_protocol = cfg.DATA.PROTOCOL
        from pathlib import Path
        import hashlib
        if getattr(settings, 'v051_enabled', False) and cfg.DATA.PROTOCOL == 'v051_internal_development':
            manifest_path = cfg.DATA.V051_MANIFEST
        elif getattr(settings, 'v07_enabled', False) and cfg.DATA.PROTOCOL == 'internal_development':
            manifest_path = cfg.DATA.V07_MANIFEST
        elif any(getattr(settings, name, False) for name in
                 ('v05_enabled', 'v051_enabled', 'v052_enabled', 'v06_enabled', 'v061_enabled', 'v07_enabled')):
            manifest_path = cfg.DATA.V05_MANIFEST
        else:
            manifest_path = cfg.DATA.V04_MANIFEST
        settings.manifest_sha256 = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    elif settings.script_name == 'sst_samtrack' and (getattr(settings, 'v05_enabled', False) or
          getattr(settings, 'v051_enabled', False) or getattr(settings, 'v052_enabled', False) or
          getattr(settings, 'v06_enabled', False) or getattr(settings, 'v061_enabled', False) or
          getattr(settings, 'v07_enabled', False)):
        raise ValueError('v0.5 requires TRAIN_ONLY and official_full_train')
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

    dual_view_r2b = (getattr(settings, 'v052_enabled', False) and
                     cfg.MODEL.V052.EXPERIMENT_STAGE == 'r2b')
    if dual_view_r2b:
        from sst_samtrack_v052.processing import DualViewProcessing
        processing_class = DualViewProcessing
        dual_args = dict(context_side_fraction=cfg.MODEL.V052.CONTEXT_SIDE_FRACTION,
                         context_output_size=cfg.DATA.SEARCH.SIZE)
    else:
        processing_class = processing.STARKProcessing
        dual_args = {}

    data_processing_train = processing_class(search_area_factor=search_area_factor,
                                                       output_sz=output_sz,
                                                       center_jitter_factor=settings.center_jitter_factor,
                                                       scale_jitter_factor=settings.scale_jitter_factor,
                                                       mode='sequence',
                                                       transform=transform_train,
                                                       joint_transform=transform_joint,
                                                       settings=settings, **dual_args)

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
                                            frame_sample_mode=sampler_mode, train_cls=train_cls,
                                            multi_domain=(getattr(settings, 'v04_enabled', False) or
                                                          getattr(settings, 'v05_enabled', False) or getattr(settings, 'v051_enabled', False) or getattr(settings, 'v052_enabled', False) or getattr(settings, 'v06_enabled', False) or
                                                          getattr(settings, 'v061_enabled', False) or getattr(settings, 'v07_enabled', False)),
                                            c_max=cfg.MODEL.V04.C_MAX,
                                            record_coverage=getattr(settings, 'v052_enabled', False))
    if settings.script_name == 'sst_samtrack':
        import hashlib
        import json
        sources = (dataset_train.datasets if (getattr(settings, 'v04_enabled', False) or
                                             getattr(settings, 'v05_enabled', False) or getattr(settings, 'v051_enabled', False) or getattr(settings, 'v052_enabled', False) or getattr(settings, 'v06_enabled', False) or
                                             getattr(settings, 'v061_enabled', False) or getattr(settings, 'v07_enabled', False))
                   else [dataset_train.datasets])
        manifest = []
        for source in sources:
            if hasattr(source, 'sequences'):
                manifest.extend((str(source.root), sequence.name, len(sequence.frames))
                                for sequence in source.sequences)
            else:
                manifest.extend((str(source.HOTDataRootDir), name,
                                 len(source.all_img_info_dic[name]['hsi']))
                                for name in source.sequence_list)
        summary = {'sequences': manifest, 'bands': cfg.DATA.TRAIN.DATASETS_NAME,
                   'native_scale': cfg.DATA.NATIVE_SCALE,
                   'annotation_scale': cfg.DATA.ANNOTATION_SCALE}
        settings.data_split_digest = hashlib.sha256(
            json.dumps(summary, sort_keys=True).encode('utf-8')).hexdigest()

    train_sampler = DistributedSampler(dataset_train) if settings.local_rank != -1 else None
    shuffle = False if settings.local_rank != -1 else True

    loader_train = LTRLoader('train', dataset_train, training=True, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=shuffle,
                             num_workers=cfg.TRAIN.NUM_WORKER, drop_last=True, stack_dim=1, sampler=train_sampler)

    # Validation samplers and loaders
    if settings.script_name == 'sst_samtrack' and cfg.TRAIN.TRAIN_ONLY:
        settings.has_independent_validation = False
        settings.validation_root = None
        return loader_train, None
    if settings.script_name == 'sst_samtrack' and getattr(settings, 'v04_enabled', False) and cfg.DATA.V04_MANIFEST:
        from pathlib import Path
        settings.has_independent_validation = True
        settings.validation_root = str(Path(cfg.DATA.V04_MANIFEST).resolve()) + ':val'
    elif settings.script_name == 'sst_samtrack':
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
                                          frame_sample_mode=sampler_mode, train_cls=train_cls,
                                          multi_domain=(getattr(settings, 'v04_enabled', False) or
                                                        getattr(settings, 'v05_enabled', False) or getattr(settings, 'v051_enabled', False) or getattr(settings, 'v06_enabled', False) or
                                                        getattr(settings, 'v061_enabled', False) or getattr(settings, 'v07_enabled', False)),
                                          c_max=cfg.MODEL.V04.C_MAX)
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
