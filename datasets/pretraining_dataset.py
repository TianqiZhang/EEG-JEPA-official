import pickle

import lmdb
import torch
from torch.utils.data import Dataset

from utils.util import to_tensor


class PretrainingDataset(Dataset):
    """LMDB-backed EEG pretraining dataset.

    The original CBraMod LMDB stores each value as a raw numpy patch. The TUH
    EEG-JEPA stores a dict with an EEG patch and a valid-token grid so
    missing/padded channels can be excluded from masking and loss.
    """

    def __init__(self, dataset_dir, max_samples=None, return_metadata=False):
        super(PretrainingDataset, self).__init__()
        self.dataset_dir = dataset_dir
        self.return_metadata = return_metadata
        self.db = None
        self._open_db()
        with self.db.begin(write=False) as txn:
            raw_keys = txn.get('__keys__'.encode())
            if raw_keys is None:
                raise RuntimeError(f'LMDB at {dataset_dir} is missing __keys__')
            self.keys = pickle.loads(raw_keys)
        if max_samples is not None:
            self.keys = self.keys[:int(max_samples)]

    def _open_db(self):
        if self.db is None:
            self.db = lmdb.open(
                self.dataset_dir,
                readonly=True,
                lock=False,
                readahead=True,
                meminit=False,
                max_readers=4096,
            )

    def __getstate__(self):
        state = self.__dict__.copy()
        state['db'] = None
        return state

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        self._open_db()
        key = self.keys[idx]

        with self.db.begin(write=False) as txn:
            raw_value = txn.get(key.encode())
        if raw_value is None:
            raise KeyError(f'Missing LMDB key: {key}')

        value = pickle.loads(raw_value)

        if isinstance(value, dict):
            x = to_tensor(value['x'])
            valid_grid = torch.as_tensor(value['valid_grid'], dtype=torch.bool)
            if self.return_metadata:
                metadata = {
                    k: v for k, v in value.items()
                    if k not in {'x', 'valid_grid'}
                }
                metadata['key'] = key
                return x, valid_grid, metadata
            return x, valid_grid

        return to_tensor(value)

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

