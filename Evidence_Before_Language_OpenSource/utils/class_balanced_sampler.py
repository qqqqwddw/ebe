import random
from collections import defaultdict

from torch.utils.data import Sampler


class ClassBalancedBatchSampler(Sampler):
    """Build same-class mini-batches for any integer class labels."""

    def __init__(self, dataset, batch_size, world_size=1, rank=0):
        super().__init__(dataset)
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.world_size = max(1, int(world_size))
        self.rank = int(rank)

        indices_by_class = defaultdict(list)
        for idx in range(len(dataset)):
            cls = int(dataset.cls_labels[idx])
            indices_by_class[cls].append(idx)

        self.original_indices = {
            cls: indices.copy() for cls, indices in sorted(indices_by_class.items())
        }

        print(f"\nRank {self.rank} - Dataset statistics:")
        for cls, indices in self.original_indices.items():
            print(f"Class {cls}: {len(indices)} images")

    def __iter__(self):
        all_batches = []
        for _, indices in self.original_indices.items():
            indices = indices.copy()
            random.shuffle(indices)
            for i in range(0, len(indices) - self.batch_size + 1, self.batch_size):
                all_batches.append(indices[i : i + self.batch_size])

        random.shuffle(all_batches)
        if self.world_size > 1:
            all_batches = all_batches[self.rank :: self.world_size]
        return iter(all_batches)

    def __len__(self):
        total_batches = sum(len(indices) // self.batch_size for indices in self.original_indices.values())
        if self.world_size > 1:
            return total_batches // self.world_size
        return total_batches
