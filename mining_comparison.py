import pandas as pd
import time
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

def load_data(filepath):
    transactions = []
    with open(filepath, 'r') as f:
        for line in f:
            transactions.append(line.strip().split())
    return transactions

def process_data(transactions):
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    return df

def measure_time(algorithm, df, min_support):
    start_time = time.time()
    if algorithm == 'apriori':
        frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)
    elif algorithm == 'fpgrowth':
        frequent_itemsets = fpgrowth(df, min_support=min_support, use_colnames=True)
    elapsed_time = time.time() - start_time
    return frequent_itemsets, elapsed_time

def main():
    filepath = 'BMS1_itemset_mining.txt'
    print("Loading data...")
    transactions = load_data(filepath)
    print(f"Total transactions: {len(transactions)}")
    
    # 1. Dataset size comparison
    dataset_fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    compare_support = 0.003 # 0.3% support to generate enough frequent itemsets to test the algorithms properly
    
    print(f"\n--- Performance Comparison across Dataset Sizes (min_support={compare_support*100}%) ---")
    print(f"{'Fraction':<10} | {'Apriori Time (s)':<18} | {'FP-Growth Time (s)':<18}")
    
    for frac in dataset_fractions:
        subset_size = int(len(transactions) * frac)
        subset_trans = transactions[:subset_size]
        df_subset = process_data(subset_trans)
        
        _, time_apriori = measure_time('apriori', df_subset, compare_support)
        _, time_fp = measure_time('fpgrowth', df_subset, compare_support)
        
        print(f"{frac:<10} | {time_apriori:<18.4f} | {time_fp:<18.4f}")

    # Low support testing to find some rules
    print("\n--- Testing Lower Support/Confidence to find actual rules ---")
    df_full = process_data(transactions)
    
    low_combinations = [(0.005, 0.50), (0.003, 0.30)]
    for min_support, min_confidence in low_combinations:
        print(f"\nEvaluating: Support={min_support*100}%, Confidence={min_confidence*100}%")
        ap_items, time_ap = measure_time('apriori', df_full, min_support)
        if not ap_items.empty:
            ap_rules = association_rules(ap_items, metric="confidence", min_threshold=min_confidence)
            print(f"Apriori   - Time: {time_ap:.4f}s | Rules: {len(ap_rules)}")
        else:
            print(f"Apriori   - Time: {time_ap:.4f}s | Rules: 0")

        fp_items, time_fp = measure_time('fpgrowth', df_full, min_support)
        if not fp_items.empty:
            fp_rules = association_rules(fp_items, metric="confidence", min_threshold=min_confidence)
            print(f"FP-Growth - Time: {time_fp:.4f}s | Rules: {len(fp_rules)}")
        else:
            print(f"FP-Growth - Time: {time_fp:.4f}s | Rules: 0")


    # 2. Testing specific combinations (Support 20-40%, Confidence 70-90%)
    print("\n--- Testing High Support and Confidence Combinations (From prompt requirements) ---")
    
    combinations = [
        (0.20, 0.70),
        (0.30, 0.80),
        (0.40, 0.90)
    ]
    
    for min_support, min_confidence in combinations:
        print(f"\nEvaluating: Support={min_support*100}%, Confidence={min_confidence*100}%")
        
        # Apriori
        apriori_itemsets, time_ap = measure_time('apriori', df_full, min_support)
        num_ap_rules = len(association_rules(apriori_itemsets, metric="confidence", min_threshold=min_confidence)) if not apriori_itemsets.empty else 0
            
        # FP-Growth
        fp_itemsets, time_fp = measure_time('fpgrowth', df_full, min_support)
        num_fp_rules = len(association_rules(fp_itemsets, metric="confidence", min_threshold=min_confidence)) if not fp_itemsets.empty else 0
            
        print(f"Apriori   - Time: {time_ap:.4f}s | Rules generated: {num_ap_rules}")
        print(f"FP-Growth - Time: {time_fp:.4f}s | Rules generated: {num_fp_rules}")

if __name__ == '__main__':
    main()
