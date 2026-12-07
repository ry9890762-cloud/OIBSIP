import matplotlib.pyplot as plt

# Missing values before and after cleaning
labels = ["Before Cleaning", "After Cleaning"]
values = [22, 0]

plt.figure(figsize=(8, 5))
plt.bar(labels, values)

plt.title("Missing Values Before vs After Cleaning")
plt.xlabel("Cleaning Status")
plt.ylabel("Number of Missing Values")

plt.savefig("missing_values_comparison.png")
plt.show()

print("Comparison graph saved successfully!")

# Duplicate Records Comparison Graph
labels = ["Before Cleaning", "After Cleaning"]
values = [4, 0]

plt.figure(figsize=(8, 5))
plt.bar(labels, values)

plt.title("Duplicate Records Before vs After Cleaning")
plt.xlabel("Cleaning Status")
plt.ylabel("Duplicate Records")

plt.savefig("duplicates_comparison.png")
plt.show()

print("Duplicate graph saved successfully!")