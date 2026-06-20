import os
import pandas as pd
from PIL import Image

def audit_dataset(base_path):
    print(f"--- Auditing Dataset: {base_path} ---")
    if not os.path.exists(base_path):
        print(f"Error: Path {base_path} not found.")
        return
    
    data = []
    classes = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    
    for cls in classes:
        cls_path = os.path.join(base_path, cls)
        count = len([f for f in os.listdir(cls_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
        data.append({"Class": cls, "Image Count": count})
    
    df = pd.DataFrame(data)
    df["Percentage"] = (df["Image Count"] / df["Image Count"].sum()) * 100
    
    print("\nDataset Statistics:")
    print(df.to_string(index=False))
    
    # Save statistics
    # df.to_csv("dataset_stats.csv", index=False)
    return df

if __name__ == "__main__":
    DATASET_PATH = "datasets/oral_diseases"
    audit_dataset(DATASET_PATH)
