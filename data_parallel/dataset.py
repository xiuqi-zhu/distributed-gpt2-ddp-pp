from random import Random
import torch
from torch.utils.data import DataLoader
import torch.distributed as dist


class Partition():
    def __init__(self, data, index):
        self.data = data
        self.index = index
    
    def __len__(self):
        return len(self.index)
    
    def __getitem__(self, index):
        '''Given index, get the data according to the partitioned index'''
        return self.data[self.index[index]]

class DataPartitioner():
    def __init__(self, data, sizes=[0.7, 0.2, 0.1], seed=1234):
        self.data = data
        self.partitions = []
        rng = Random()
        rng.seed(seed)
        ''' Create indices for different partitions
        1. Create indices and use `rng` to shuffle indices
        2. Create different partitions of indices according to `sizes` and store in `self.partitions`
        '''
        n = len(data)
        indices = list(range(n))
        rng.shuffle(indices)
        fracs = [s / sum(sizes) for s in sizes]
        lengths = [int(f * n) for f in fracs]
        for i in range(n - sum(lengths)):
            lengths[i % len(lengths)] += 1
        start = 0
        for ln in lengths:
            self.partitions.append(indices[start : start + ln])
            start += ln

    def use(self, partition):
        ''' Return a simple dataset class `Partiton` by original data and partitioned indices

        Just one line of code. Think it simply.
        '''
        return Partition(self.data, self.partitions[partition])

def partition_dataset(rank, world_size, dataset, batch_size=128, collate_fn=None):
    """ Partitioning training dataset of the Machine Translation

    Returns:
        DataLoader: partitioned dataloader
    
    Hint:
    1. Calculate the partitioned batch size
    2. Create a partitioner class `DataPartitioner` with dataset and the list of partitioned sizes
    3. Get the current partition dataset given `rank`, use the `use` function in DataPartitioner
    4. Wrap the dataset with `DataLoader`, remember to customize the `collate_fn`
    """
    per_device_bsz = max(1, batch_size // world_size)
    fracs = [1.0 / world_size] * world_size
    partitioner = DataPartitioner(dataset, sizes=fracs)
    subset = partitioner.use(rank)
    return DataLoader(
        subset, batch_size=per_device_bsz, shuffle=False, collate_fn=collate_fn
    )
