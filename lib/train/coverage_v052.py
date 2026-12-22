"""Actual v0.5.2 sampler draw coverage, kept outside the model and loss."""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


class CoverageRecorder:
    def __init__(self, settings, datasets):
        rank = max(int(settings.local_rank), 0)
        self.path = Path(settings.save_dir) / f'v052_coverage_rank{rank}.json'
        self.manifest_sha256 = settings.manifest_sha256
        self.eligible_search = {}
        for dataset in datasets:
            for sequence in dataset.sequences:
                key = dataset.get_name() + '/' + sequence.name
                valid = dataset.get_sequence_info(dataset.sequence_list.index(sequence.name))['valid']
                self.eligible_search[key] = max(int(valid.sum()) - 1, 0)
        self.search = defaultdict(set)
        self.template = defaultdict(set)
        self.draws = Counter()
        self.epochs = []
        if self.path.is_file():
            saved = json.loads(self.path.read_text())
            if saved['manifest_sha256'] != self.manifest_sha256:
                raise ValueError('v0.5.2 resumed coverage manifest differs')
            self.search.update({key: set(value) for key, value in saved['search_frames'].items()})
            self.template.update({key: set(value) for key, value in saved['template_frames'].items()})
            self.draws.update(saved['draws'])
            self.epochs = saved['epochs']
        self.epoch_draws = Counter()
        self.epoch_search = defaultdict(set)

    def state_dict(self):
        """Snapshot coverage at the exact checkpoint epoch."""
        if self.epoch_draws or self.epoch_search:
            raise RuntimeError('cannot checkpoint partial v0.5.2 coverage epoch')
        return {
            'manifest_sha256': self.manifest_sha256,
            'eligible_search_frames': dict(self.eligible_search),
            'draws': dict(self.draws),
            'search_frames': {key: sorted(value) for key, value in self.search.items()},
            'template_frames': {key: sorted(value) for key, value in self.template.items()},
            'epochs': list(self.epochs),
        }

    def load_state_dict(self, state, checkpoint_epoch):
        if state['manifest_sha256'] != self.manifest_sha256:
            raise ValueError('v0.5.2 resumed coverage manifest differs')
        if state['eligible_search_frames'] != self.eligible_search:
            raise ValueError('v0.5.2 resumed coverage eligibility differs')
        epochs = state['epochs']
        if not epochs or epochs[-1]['epoch'] != checkpoint_epoch:
            raise ValueError('v0.5.2 coverage/checkpoint epoch mismatch')
        self.draws = Counter(state['draws'])
        self.search = defaultdict(set, {key: set(value) for key, value in state['search_frames'].items()})
        self.template = defaultdict(set, {key: set(value) for key, value in state['template_frames'].items()})
        self.epochs = list(epochs)
        self.epoch_draws.clear()
        self.epoch_search.clear()
        self._write()

    def add_batch(self, data):
        keys = data['sequence_key']
        templates = data['template_frame_ids'].cpu().tolist()
        searches = data['search_frame_ids'].cpu().tolist()
        for column, key in enumerate(keys):
            if key not in self.eligible_search:
                raise ValueError('sampled sequence is absent from official manifest: ' + key)
            self.draws[key] += 1
            self.epoch_draws[key] += 1
            self.template[key].update(int(row[column]) for row in templates)
            values = {int(row[column]) for row in searches}
            self.search[key].update(values)
            self.epoch_search[key].update(values)

    def finish_epoch(self, epoch):
        if self.epochs and epoch <= self.epochs[-1]['epoch']:
            raise ValueError('v0.5.2 coverage epoch would overwrite prior record')
        domain_draws = Counter()
        for key, count in self.epoch_draws.items():
            domain_draws[key.split('/')[0]] += count
        self.epochs.append({
            'epoch': epoch, 'draws': sum(self.epoch_draws.values()),
            'sequences_drawn': len(self.epoch_draws),
            'unique_search_frames_this_epoch': sum(map(len, self.epoch_search.values())),
            'domain_draws': dict(domain_draws),
            'cumulative_sequences_drawn': sum(bool(self.draws[key]) for key in self.eligible_search),
            'cumulative_unique_search_frames': sum(map(len, self.search.values())),
            'eligible_search_frames': sum(self.eligible_search.values()),
        })
        self.epoch_draws.clear()
        self.epoch_search.clear()
        self._write()

    def _write(self):
        result = {
            'protocol': 'official_full_train', 'manifest_sha256': self.manifest_sha256,
            'scope': 'one training rank; union ranks before global coverage claims',
            **self.state_dict(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(result, separators=(',', ':')) + '\n')
        os.replace(temporary, self.path)
