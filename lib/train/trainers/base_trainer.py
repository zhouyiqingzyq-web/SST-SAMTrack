import os
import glob
import torch
import traceback
from lib.train.admin import multigpu
from torch.utils.data.distributed import DistributedSampler


class BaseTrainer:
    """Base trainer class. Contains functions for training and saving/loading checkpoints.
    Trainer classes should inherit from this one and overload the train_epoch function."""

    def __init__(self, actor, loaders, optimizer, settings, lr_scheduler=None):
        """
        args:
            actor - The actor for training the network
            loaders - list of dataset loaders, e.g. [train_loader, val_loader]. In each epoch, the trainer runs one
                        epoch for each loader.
            optimizer - The optimizer used for training, e.g. Adam
            settings - Training settings
            lr_scheduler - Learning rate scheduler
        """
        self.actor = actor
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.loaders = loaders

        self.update_settings(settings)

        self.epoch = 0
        self.stats = {}

        self.device = getattr(settings, 'device', None)
        if self.device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() and settings.use_gpu else "cpu")

        self.actor.to(self.device)
        self.settings = settings

    def update_settings(self, settings=None):
        """Updates the trainer settings. Must be called to update internal settings."""
        if settings is not None:
            self.settings = settings

        if self.settings.env.workspace_dir is not None:
            self.settings.env.workspace_dir = os.path.expanduser(self.settings.env.workspace_dir)
            '''2021.1.4 New function: specify checkpoint dir'''
            if self.settings.save_dir is None:
                self._checkpoint_dir = os.path.join(self.settings.env.workspace_dir, 'checkpoints')
            else:
                self._checkpoint_dir = os.path.join(self.settings.save_dir, 'checkpoints')
            print("checkpoints will be saved to %s" % self._checkpoint_dir)

            if self.settings.local_rank in [-1, 0]:
                if not os.path.exists(self._checkpoint_dir):
                    print("Training with multiple GPUs. checkpoints directory doesn't exist. "
                          "Create checkpoints directory")
                    os.makedirs(self._checkpoint_dir)
        else:
            self._checkpoint_dir = None

    def train(self, max_epochs, load_latest=False, fail_safe=True, load_previous_ckpt=False, distill=False):
        """Do training for the given number of epochs.
        args:
            max_epochs - Max number of training epochs,
            load_latest - Bool indicating whether to resume from latest epoch.
            fail_safe - Bool indicating whether the training to automatically restart in case of any crashes.
        """

        epoch = -1
        num_tries = 1
        for i in range(num_tries):
            try:
                if load_latest:
                    self.load_checkpoint()
                coverage = getattr(self, 'v052_coverage', None)
                if coverage is not None and coverage.epochs and (
                        self.epoch == 0 or coverage.epochs[-1]['epoch'] != self.epoch):
                    raise ValueError('v0.5.2 coverage exists without matching resumed checkpoint')
                if load_previous_ckpt:
                    directory = '{}/{}'.format(self._checkpoint_dir, self.settings.project_path_prv)
                    self.load_state_dict(directory)
                if distill:
                    directory_teacher = '{}/{}'.format(self._checkpoint_dir, self.settings.project_path_teacher)
                    self.load_state_dict(directory_teacher, distill=True)
                for epoch in range(self.epoch+1, max_epochs+1):
                    self.epoch = epoch

                    self.train_epoch()

                    if self.lr_scheduler is not None:
                        if self.settings.scheduler_type != 'cosine':
                            self.lr_scheduler.step()
                        else:
                            self.lr_scheduler.step(epoch - 1)
                    save_every_epoch = getattr(self.settings, "save_every_epoch", False)
                    if save_every_epoch or epoch % 10 == 0:
                        if self._checkpoint_dir:
                            if self.settings.local_rank in [-1, 0]:
                                self.save_checkpoint()
            except:
                print('Training crashed at epoch {}'.format(epoch))
                if fail_safe:
                    self.epoch -= 1
                    load_latest = True
                    print('Traceback for the error!')
                    print(traceback.format_exc())
                    print('Restarting training from last epoch ...')
                else:
                    raise

        print('Finished training!')

    def train_epoch(self):
        raise NotImplementedError

    def save_checkpoint(self):
        """Saves a checkpoint of the network and other variables."""

        net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net

        actor_type = type(self.actor).__name__
        net_type = type(net).__name__
        state = {
            'epoch': self.epoch,
            'actor_type': actor_type,
            'net_type': net_type,
            'net': net.state_dict(),
            'net_info': getattr(net, 'info', None),
            'constructor': getattr(net, 'constructor', None),
            'optimizer': self.optimizer.state_dict(),
            'stats': self.stats,
            'settings': self.settings
        }
        if actor_type == 'SSTSAMTrackActor':
            import copy
            import dataclasses
            state['sst_samtrack'] = {
                'global_step': getattr(self, 'global_step', 0),
                'scheduler': self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
                'scaler': self.scaler.state_dict() if getattr(self, 'use_amp', False) else None,
                'rng_cpu': torch.get_rng_state(),
                'rng_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'model_config': dataclasses.asdict(net.config),
                'training_config': copy.deepcopy(self.actor.cfg),
                'seed': getattr(self.settings, 'seed', None),
                'data_split_digest': getattr(self.settings, 'data_split_digest', None),
                'data_protocol': getattr(self.settings, 'data_protocol', None),
                'manifest_sha256': getattr(self.settings, 'manifest_sha256', None),
                'validation_root': getattr(self.settings, 'validation_root', None),
                'sam2_load_report': (getattr(net.backbone, 'load_report', None)
                                     if hasattr(net, 'backbone') else
                                     getattr(getattr(net, 'sam_prior', None), 'load_report', None)),
                'pretrain_report': getattr(net, 'pretrain_report', None),
            }
            if net_type == 'SSTSAMTrackV052':
                if getattr(self, 'v052_coverage', None) is None:
                    raise RuntimeError('v0.5.2 checkpoint requires coverage recorder')
                state['sst_samtrack']['coverage'] = self.v052_coverage.state_dict()

        directory = '{}/{}'.format(self._checkpoint_dir, self.settings.project_path)
        print(directory)
        if not os.path.exists(directory):
            print("directory doesn't exist. creating...")
            os.makedirs(directory)

        # First save as a tmp file
        tmp_file_path = '{}/{}_ep{:04d}.tmp'.format(directory, net_type, self.epoch)
        torch.save(state, tmp_file_path)

        file_path = '{}/{}_ep{:04d}.pth.tar'.format(directory, net_type, self.epoch)

        # Now rename to actual checkpoint. os.rename seems to be atomic if files are on same filesystem. Not 100% sure
        os.rename(tmp_file_path, file_path)
        if actor_type == 'SSTSAMTrackActor':
            import hashlib
            digest = hashlib.sha256()
            with open(file_path, 'rb') as checkpoint_file:
                for chunk in iter(lambda: checkpoint_file.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            with open(file_path + '.sha256', 'w') as hash_file:
                hash_file.write(digest.hexdigest() + '\n')

    def load_checkpoint(self, checkpoint = None, fields = None, ignore_fields = None, load_constructor = False):
        """Loads a network checkpoint file.

        Can be called in three different ways:
            load_checkpoint():
                Loads the latest epoch from the workspace. Use this to continue training.
            load_checkpoint(epoch_num):
                Loads the network at the given epoch number (int).
            load_checkpoint(path_to_checkpoint):
                Loads the file from the given absolute path (str).
        """

        net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net

        actor_type = type(self.actor).__name__
        net_type = type(net).__name__

        if checkpoint is None:
            # Load most recent checkpoint
            checkpoint_list = sorted(glob.glob('{}/{}/{}_ep*.pth.tar'.format(self._checkpoint_dir,
                                                                             self.settings.project_path, net_type)))
            if checkpoint_list:
                checkpoint_path = checkpoint_list[-1]
            else:
                print('No matching checkpoint file found')
                return
        elif isinstance(checkpoint, int):
            # Checkpoint is the epoch number
            checkpoint_path = '{}/{}/{}_ep{:04d}.pth.tar'.format(self._checkpoint_dir, self.settings.project_path,
                                                                 net_type, checkpoint)
        elif isinstance(checkpoint, str):
            # checkpoint is the path
            if os.path.isdir(checkpoint):
                checkpoint_list = sorted(glob.glob('{}/*_ep*.pth.tar'.format(checkpoint)))
                if checkpoint_list:
                    checkpoint_path = checkpoint_list[-1]
                else:
                    raise Exception('No checkpoint found')
            else:
                checkpoint_path = os.path.expanduser(checkpoint)
        else:
            raise TypeError

        # Load network
        if actor_type == 'SSTSAMTrackActor':
            import hashlib
            hash_path = checkpoint_path + '.sha256'
            if not os.path.isfile(hash_path):
                raise FileNotFoundError('SST-SAMTrack checkpoint hash is missing: ' + hash_path)
            with open(hash_path) as hash_file:
                expected_hash = hash_file.read().strip()
            digest = hashlib.sha256()
            with open(checkpoint_path, 'rb') as checkpoint_file:
                for chunk in iter(lambda: checkpoint_file.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected_hash:
                raise ValueError('SST-SAMTrack checkpoint hash mismatch: ' + checkpoint_path)
        # These are locally generated trainer checkpoints containing Settings and
        # statistics objects. PyTorch 2.6+ requires an explicit trusted load.
        checkpoint_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        assert net_type == checkpoint_dict['net_type'], 'Network is not of correct type.'

        if fields is None:
            fields = checkpoint_dict.keys()
        if ignore_fields is None:
            ignore_fields = ['settings']

            # Never load the scheduler. It exists in older checkpoints.
        ignore_fields.extend(['lr_scheduler', 'constructor', 'net_type', 'actor_type', 'net_info'])
        if actor_type == 'SSTSAMTrackActor':
            ignore_fields.append('sst_samtrack')
            metadata = checkpoint_dict.get('sst_samtrack')
            if metadata is None:
                raise ValueError('SST-SAMTrack checkpoint lacks resume metadata')
            import dataclasses
            saved_model_config = metadata['model_config']
            current_model_config = dataclasses.asdict(net.config)
            if net_type == 'SSTSAMTrackV06':
                from sst_samtrack_v06.model import V06Config
                saved_model_config = dataclasses.asdict(V06Config(**saved_model_config))
            if net_type == 'SSTSAMTrackV061':
                from sst_samtrack_v061.model import V061Config
                saved_model_config = dataclasses.asdict(V061Config(**saved_model_config))
            if net_type == 'SSTSAMTrackV07':
                from sst_samtrack_v07.model import V07Config
                saved_model_config = dataclasses.asdict(V07Config(**saved_model_config))
            if net_type == 'SSTSAMTrackV051':
                from sst_samtrack_v051.model import V051Config
                saved_model_config = dataclasses.asdict(V051Config(**saved_model_config))
            if net_type == 'SSTSAMTrackV052':
                from sst_samtrack_v052.model import V052Config
                saved_model_config = dataclasses.asdict(V052Config(**saved_model_config))
                if metadata.get('coverage') is None or getattr(self, 'v052_coverage', None) is None:
                    raise ValueError('v0.5.2 checkpoint lacks exact coverage state')
                if metadata['coverage']['manifest_sha256'] != getattr(self.settings, 'manifest_sha256', None):
                    raise ValueError('v0.5.2 checkpoint coverage manifest differs')
            if saved_model_config != current_model_config:
                raise ValueError('SST-SAMTrack resume model configuration changed')
            if metadata.get('training_config') is not None and metadata['training_config'] != self.actor.cfg:
                from copy import deepcopy
                old_config = deepcopy(metadata['training_config'])
                new_config = deepcopy(self.actor.cfg)
                if ('SAM_ENABLED' not in old_config.MODEL.V04 and
                        new_config.MODEL.V04.SAM_ENABLED is True):
                    # Historical checkpoints predate the default-on R0c switch.
                    old_config.MODEL.V04.SAM_ENABLED = True
                if ('V051_MANIFEST' not in old_config.DATA and
                        'V051_MANIFEST' in new_config.DATA and
                        new_config.DATA.V051_MANIFEST == ''):
                    # The disabled v0.5.1 diagnostic split field must not
                    # invalidate strict resume of historical checkpoints.
                    old_config.DATA.V051_MANIFEST = ''
                if ('V061' not in old_config.MODEL and 'V061' in new_config.MODEL and
                        not new_config.MODEL.V061.ENABLED):
                    # Adding a disabled version registry must not invalidate
                    # strict resume of older V03–V06 checkpoints.
                    old_config.MODEL.V061 = deepcopy(new_config.MODEL.V061)
                if ('V07' not in old_config.MODEL and 'V07' in new_config.MODEL and
                        not new_config.MODEL.V07.ENABLED):
                    old_config.MODEL.V07 = deepcopy(new_config.MODEL.V07)
                elif (net_type != 'SSTSAMTrackV07' and 'V07' in old_config.MODEL and
                      'V07' in new_config.MODEL and not new_config.MODEL.V07.ENABLED):
                    # New disabled v0.7 registry keys must not prevent a
                    # historical v0.2–v0.6.1 checkpoint from resuming.
                    for name, value in new_config.MODEL.V07.items():
                        old_config.MODEL.V07.setdefault(name, deepcopy(value))
                if ('V051' not in old_config.MODEL and 'V051' in new_config.MODEL and
                        not new_config.MODEL.V051.ENABLED):
                    old_config.MODEL.V051 = deepcopy(new_config.MODEL.V051)
                if (net_type == 'SSTSAMTrackV06' and 'CG_WEIGHT' not in old_config.MODEL.V06 and
                        new_config.MODEL.V06.CG_WEIGHT == 1.0):
                    old_config.MODEL.V06.CG_WEIGHT = 1.0
                if net_type == 'SSTSAMTrackV061':
                    for name in ('CSTP_SPATIAL_DEPTH', 'CSTP_TEMPORAL_DEPTH'):
                        old_config.MODEL.V061.setdefault(name, 1)
                extend_v061 = (net_type == 'SSTSAMTrackV061' and
                               new_config.TRAIN.EPOCH > old_config.TRAIN.EPOCH)
                if extend_v061:
                    old_config.TRAIN.EPOCH = new_config.TRAIN.EPOCH
                if old_config != new_config:
                    raise ValueError('SST-SAMTrack resume training configuration changed')
            if metadata.get('data_split_digest') is not None and (
                    metadata['data_split_digest'] != getattr(self.settings, 'data_split_digest', None)):
                raise ValueError('SST-SAMTrack resume data split changed')
            if metadata.get('data_protocol') != getattr(self.settings, 'data_protocol', None):
                raise ValueError('SST-SAMTrack resume data protocol changed')
            if metadata.get('manifest_sha256') != getattr(self.settings, 'manifest_sha256', None):
                raise ValueError('SST-SAMTrack resume manifest changed')
            if metadata.get('validation_root') != getattr(self.settings, 'validation_root', None):
                raise ValueError('SST-SAMTrack resume validation split changed')
            current_sam_report = (getattr(net.backbone, 'load_report', None)
                                  if hasattr(net, 'backbone') else
                                  getattr(getattr(net, 'sam_prior', None), 'load_report', None))
            if current_sam_report is not None and metadata.get('sam2_load_report') != current_sam_report:
                raise ValueError('SST-SAMTrack resume SAM2 initialization changed')

        # Load all fields
        for key in fields:
            if key in ignore_fields:
                continue
            if key == 'net':
                net.load_state_dict(checkpoint_dict[key], strict=(actor_type == 'SSTSAMTrackActor'))
            elif key == 'optimizer':
                if actor_type == 'SSTSAMTrackActor':
                    self.optimizer.load_state_dict(checkpoint_dict[key])
            else:
                setattr(self, key, checkpoint_dict[key])

        # Set the net info
        if load_constructor and 'constructor' in checkpoint_dict and checkpoint_dict['constructor'] is not None:
            net.constructor = checkpoint_dict['constructor']
        if 'net_info' in checkpoint_dict and checkpoint_dict['net_info'] is not None:
            net.info = checkpoint_dict['net_info']

        # Update the epoch in lr scheduler
        if actor_type == 'SSTSAMTrackActor':
            if hasattr(net, 'backbone'):
                net.backbone.load_report = metadata.get('sam2_load_report')
            elif getattr(net, 'sam_prior', None) is not None:
                net.sam_prior.load_report = metadata.get('sam2_load_report')
            net.pretrain_report = metadata.get('pretrain_report')
            self.global_step = metadata['global_step']
            if metadata['scheduler'] is not None and self.lr_scheduler is not None:
                self.lr_scheduler.load_state_dict(metadata['scheduler'])
            if metadata['scaler'] is not None and getattr(self, 'use_amp', False):
                self.scaler.load_state_dict(metadata['scaler'])
            torch.set_rng_state(metadata['rng_cpu'])
            if metadata['rng_cuda'] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(metadata['rng_cuda'])
            if net_type == 'SSTSAMTrackV052':
                self.v052_coverage.load_state_dict(metadata['coverage'], self.epoch)
        elif 'epoch' in fields:
            self.lr_scheduler.last_epoch = self.epoch
        # 2021.1.10 Update the epoch in data_samplers
            for loader in self.loaders:
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(self.epoch)
        return True

    def load_state_dict(self, checkpoint=None, distill=False):
        """Loads a network checkpoint file.

        Can be called in three different ways:
            load_checkpoint():
                Loads the latest epoch from the workspace. Use this to continue training.
            load_checkpoint(epoch_num):
                Loads the network at the given epoch number (int).
            load_checkpoint(path_to_checkpoint):
                Loads the file from the given absolute path (str).
        """
        if distill:
            net = self.actor.net_teacher.module if multigpu.is_multi_gpu(self.actor.net_teacher) \
                else self.actor.net_teacher
        else:
            net = self.actor.net.module if multigpu.is_multi_gpu(self.actor.net) else self.actor.net

        net_type = type(net).__name__

        if isinstance(checkpoint, str):
            # checkpoint is the path
            if os.path.isdir(checkpoint):
                checkpoint_list = sorted(glob.glob('{}/*_ep*.pth.tar'.format(checkpoint)))
                if checkpoint_list:
                    checkpoint_path = checkpoint_list[-1]
                else:
                    raise Exception('No checkpoint found')
            else:
                checkpoint_path = os.path.expanduser(checkpoint)
        else:
            raise TypeError

        # Load network
        print("Loading pretrained model from ", checkpoint_path)
        checkpoint_dict = torch.load(checkpoint_path, map_location='cpu')

        assert net_type == checkpoint_dict['net_type'], 'Network is not of correct type.'

        missing_k, unexpected_k = net.load_state_dict(checkpoint_dict["net"], strict=False)
        print("previous checkpoint is loaded.")
        print("missing keys: ", missing_k)
        print("unexpected keys:", unexpected_k)

        return True
