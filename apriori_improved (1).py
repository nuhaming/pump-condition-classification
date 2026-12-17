import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Step 1: Prepare the transaction data
data = [
    ['bread', 'milk'],
    ['bread', 'diaper', 'beer', 'eggs'],
    ['milk', 'diaper', 'beer', 'cola'],
    ['bread', 'milk', 'diaper', 'beer'],
    ['bread', 'milk', 'diaper', 'cola']
]

print("Original Transaction Data")
for number, items in enumerate(data, 1):
    print(f"Transaction {number}: {items}")

# Step 2: Convert transactions into a True/False table
te = TransactionEncoder()
encoded_data = te.fit(data).transform(data)
df = pd.DataFrame(encoded_data, columns=te.columns_)

print("\nTransaction Table")
print(df.to_string(index=False))

# Step 3: Find frequent itemsets
itemsets = apriori(df, min_support=0.40, use_colnames=True)
itemsets['item_count'] = itemsets['itemsets'].apply(len)

# Step 4: Generate association rules (needs the original sets)
association = association_rules(itemsets, metric="confidence", min_threshold=0.70)
rules = association[
    ['antecedents', 'consequents', 'support', 'confidence', 'lift']
].copy()


# Step 5: Turn sets into readable text
def to_text(items):
    return ', '.join(sorted(items))


itemsets['itemsets'] = itemsets['itemsets'].apply(to_text)
rules['antecedents'] = rules['antecedents'].apply(to_text)
rules['consequents'] = rules['consequents'].apply(to_text)

print("\nFrequent Itemsets")
for count in [1, 2, 3]:
    print(f"\n{count}-Itemsets:")
    print(itemsets[itemsets['item_count'] == count].to_string(index=False))

# Step 6: Display rules sorted by confidence and by lift
for column in ['confidence', 'lift']:
    print(f"\nAssociation Rules by {column.title()}")
    result = rules.sort_values(by=column, ascending=False)
    print(result.round(3).to_string(index=False))

# Step 7: Save the results
itemsets.to_csv("frequent_itemsets_b.csv", index=False)
rules.to_csv("association_rules_b.csv", index=False)

print("\nApriori analysis completed successfully.")
