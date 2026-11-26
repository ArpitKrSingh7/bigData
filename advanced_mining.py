import time
import math
from itertools import combinations

# 1. Eclat (Vertical Transaction Format)
def eclat(transactions, min_support):
    start_time = time.time()
    min_support_count = min_support * len(transactions)
    
    vertical_data = {}
    for tid, transaction in enumerate(transactions):
        for item in transaction:
            if item not in vertical_data:
                vertical_data[item] = set()
            vertical_data[item].add(tid)
            
    frequent_items = {k: v for k, v in vertical_data.items() if len(v) >= min_support_count}
    frequent_itemsets = {frozenset([k]): len(v) for k, v in frequent_items.items()}
    
    items = [(k, v) for k, v in frequent_items.items()]
    
    def _eclat_recursive(prefix, items):
        while items:
            i, itids = items.pop(0)
            suffix = []
            for j, jtids in items:
                new_tids = itids.intersection(jtids)
                if len(new_tids) >= min_support_count:
                    new_itemset = prefix.union([j])
                    frequent_itemsets[new_itemset] = len(new_tids)
                    suffix.append((j, new_tids))
            _eclat_recursive(prefix.union([i]), suffix)
            
    _eclat_recursive(frozenset(), items)
    return frequent_itemsets, time.time() - start_time

# 2. PCY (Hash Variant of Apriori)
def pcy(transactions, min_support, hash_buckets=100000):
    start_time = time.time()
    min_support_count = min_support * len(transactions)
    
    # Pass 1
    item_counts = {}
    hash_table = [0] * hash_buckets
    for t in transactions:
        for item in t:
            item_counts[item] = item_counts.get(item, 0) + 1
        for i in range(len(t)):
            for j in range(i+1, len(t)):
                h = (hash(t[i]) + hash(t[j])) % hash_buckets
                hash_table[h] += 1
                
    bitmap = [count >= min_support_count for count in hash_table]
    frequent_1 = {frozenset([k]): v for k, v in item_counts.items() if v >= min_support_count}
    
    # Pass 2
    l1_items = [list(k)[0] for k in frequent_1.keys()]
    l1_items.sort()
    
    candidates_2 = []
    for i in range(len(l1_items)):
        for j in range(i+1, len(l1_items)):
            u, v = l1_items[i], l1_items[j]
            h = (hash(u) + hash(v)) % hash_buckets
            if bitmap[h]:
                candidates_2.append(frozenset([u, v]))
                
    pair_counts = {c: 0 for c in candidates_2}
    for t in transactions:
        t_set = set(t)
        for c in candidates_2:
            if c.issubset(t_set):
                pair_counts[c] += 1
                
    frequent_2 = {k: v for k, v in pair_counts.items() if v >= min_support_count}
    
    frequent_itemsets = {**frequent_1, **frequent_2}
    return frequent_itemsets, time.time() - start_time

# 3. Dynamic Itemset Counting (DIC) - Simplified Mock
def dic_simplified(transactions, min_support, block_size=10000):
    start_time = time.time()
    min_support_count = min_support * len(transactions)
    
    dashed_circles = {}
    dashed_squares = {}
    solid_circles = {}
    solid_squares = {}
    
    for t in transactions:
        for item in t:
            dashed_circles[frozenset([item])] = 0
            
    num_blocks = math.ceil(len(transactions) / block_size)
    itemset_blocks = {k: 0 for k in dashed_circles}
    
    block_idx = 0
    passes = 0
    while dashed_circles or dashed_squares:
        passes += 1
        if passes > 10: break
        
        start = block_idx * block_size
        end = min((block_idx + 1) * block_size, len(transactions))
        block = transactions[start:end]
        
        for t in block:
            t_set = set(t)
            for itemset in list(dashed_circles.keys()):
                if itemset.issubset(t_set):
                    dashed_circles[itemset] += 1
            for itemset in list(dashed_squares.keys()):
                if itemset.issubset(t_set):
                    dashed_squares[itemset] += 1
                    
        to_move_c_to_sq = []
        to_move_c_to_solid = []
        for itemset, count in dashed_circles.items():
            itemset_blocks[itemset] += 1
            if count >= min_support_count:
                to_move_c_to_sq.append(itemset)
            elif itemset_blocks[itemset] == num_blocks:
                to_move_c_to_solid.append(itemset)
                
        for itemset in to_move_c_to_sq:
            dashed_squares[itemset] = dashed_circles.pop(itemset)
            if len(itemset) == 1:
                other_squares = list(dashed_squares.keys()) + list(solid_squares.keys())
                for other in other_squares:
                    if len(other) == 1 and other != itemset:
                        new_itemset = itemset.union(other)
                        if new_itemset not in dashed_circles and new_itemset not in solid_circles \
                           and new_itemset not in dashed_squares and new_itemset not in solid_squares:
                            dashed_circles[new_itemset] = 0
                            itemset_blocks[new_itemset] = 0
                            
        for itemset in to_move_c_to_solid:
            solid_circles[itemset] = dashed_circles.pop(itemset)
            
        to_move_sq_to_solid = []
        for itemset, count in dashed_squares.items():
            if itemset not in to_move_c_to_sq:
                itemset_blocks[itemset] += 1
            if itemset_blocks[itemset] >= num_blocks:
                to_move_sq_to_solid.append(itemset)
                
        for itemset in to_move_sq_to_solid:
            solid_squares[itemset] = dashed_squares.pop(itemset)
            
        block_idx = (block_idx + 1) % num_blocks
        if not dashed_circles and not dashed_squares:
            break
            
    frequent_itemsets = {**solid_squares, **dashed_squares}
    return frequent_itemsets, time.time() - start_time

def main():
    filepath = 'BMS1_itemset_mining.txt'
    print("Loading data...")
    transactions = []
    with open(filepath, 'r') as f:
        for line in f:
            transactions.append(line.strip().split())
            
    dataset_fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    compare_support = 0.003
    print(f"\n--- Performance Comparison (min_support={compare_support*100}%) ---")
    print(f"{'Fraction':<10} | {'Eclat (s)':<12} | {'PCY (s)':<12} | {'DIC (s)':<12}")
    
    for frac in dataset_fractions:
        subset_size = int(len(transactions) * frac)
        subset_trans = transactions[:subset_size]
        
        _, time_eclat = eclat(subset_trans, compare_support)
        _, time_pcy = pcy(subset_trans, compare_support)
        _, time_dic = dic_simplified(subset_trans, compare_support)
        
        print(f"{frac:<10} | {time_eclat:<12.4f} | {time_pcy:<12.4f} | {time_dic:<12.4f}")

    print("\n--- Testing Specific Support Combinations (20% to 40%) ---")
    combinations = [0.20, 0.30, 0.40]
    for min_support in combinations:
        print(f"\nEvaluating: Support={min_support*100}%")
        
        fi_eclat, t_eclat = eclat(transactions, min_support)
        fi_pcy, t_pcy = pcy(transactions, min_support)
        fi_dic, t_dic = dic_simplified(transactions, min_support)
        
        print(f"Eclat - Time: {t_eclat:.4f}s | Frequent Itemsets: {len(fi_eclat)}")
        print(f"PCY   - Time: {t_pcy:.4f}s   | Frequent Itemsets: {len(fi_pcy)}")
        print(f"DIC   - Time: {t_dic:.4f}s   | Frequent Itemsets: {len(fi_dic)}")

if __name__ == '__main__':
    main()
