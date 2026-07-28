import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf

def prepare_dataset(dataset_dir="dataset", metadata_path="metadata.csv", graphs_dir="outputs/graphs"):
    print("Phase 1: Dataset Detection and Loading")
    classes = ["AnnualCrop", "Pasture", "PermanentCrop"]
    class_mapping = {"AnnualCrop": 0, "Pasture": 1, "PermanentCrop": 2}
    
    data = []
    
    for cls in classes:
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.exists(cls_dir):
            print(f"Warning: Directory {cls_dir} does not exist.")
            continue
        
        # Scan for images
        images = glob.glob(os.path.join(cls_dir, "*.jpg"))
        for img_path in images:
            img_name = os.path.basename(img_path)
            rel_path = os.path.join(cls, img_name).replace("\\", "/")
            data.append({
                "image_name": rel_path,
                "class_label": cls,
                "encoded_label": class_mapping[cls]
            })
            
    if not data:
        print("Error: No images found in the dataset directories.")
        return None
        
    df = pd.DataFrame(data)
    
    # Class Distribution Visualization
    class_counts = df['class_label'].value_counts()
    print("\nDataset Statistics:")
    print(class_counts.to_string())
    
    plt.figure(figsize=(8, 6))
    class_counts.plot(kind='bar', color=['#4CAF50', '#8BC34A', '#CDDC39'])
    plt.title("Class Distribution")
    plt.xlabel("Agricultural Classes")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=0)
    plt.tight_layout()
    os.makedirs(graphs_dir, exist_ok=True)
    graph_path = os.path.join(graphs_dir, "class_distribution.png")
    plt.savefig(graph_path)
    plt.close()
    print(f"\nClass distribution graph saved to {graph_path}")
    
    # Train/Validation/Test Split (70, 15, 15)
    # First split: 70% Train, 30% Temp (Val + Test)
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df['class_label'], random_state=42)
    # Second split: 50% Val, 50% Test from Temp (i.e., 15% / 15% of total)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df['class_label'], random_state=42)
    
    # We use .copy() to avoid SettingWithCopyWarning
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
    final_df = pd.concat([train_df, val_df, test_df])
    final_df.to_csv(metadata_path, index=False)
    
    print("\nDataset Split Statistics:")
    print(f"Training (70%):   {len(train_df)} images")
    print(f"Validation (15%): {len(val_df)} images")
    print(f"Testing (15%):    {len(test_df)} images")
    print(f"Total:            {len(final_df)} images")
    print(f"\nMetadata CSV generated at {metadata_path}")
    
    return final_df

def load_and_preprocess_image(image_path, label):
    # tf temporarily commented
    pass

def get_datasets(dataset_dir="dataset", metadata_path="metadata.csv", batch_size=16):
    pass


def load_and_preprocess_image(image_path, label):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [128, 128])
    img = img / 255.0 # Normalize pixel values
    
    # One-hot encoding
    label = tf.one_hot(label, depth=3)
    
    return img, label

def get_datasets(dataset_dir="dataset", metadata_path="metadata.csv", batch_size=16):
    if not os.path.exists(metadata_path):
        df = prepare_dataset(dataset_dir, metadata_path)
    else:
        df = pd.read_csv(metadata_path)
        
    def create_tf_dataset(split_df):
        paths = [os.path.join(dataset_dir, p) for p in split_df['image_name'].values]
        labels = split_df['encoded_label'].values
        
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        ds = ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = create_tf_dataset(df[df['split'] == 'train'])
    val_ds = create_tf_dataset(df[df['split'] == 'val'])
    test_ds = create_tf_dataset(df[df['split'] == 'test'])
    
    return train_ds, val_ds, test_ds

if __name__ == "__main__":
    prepare_dataset()
