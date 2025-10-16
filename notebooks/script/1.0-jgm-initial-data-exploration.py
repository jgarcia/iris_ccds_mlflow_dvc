#!/usr/bin/env python
# coding: utf-8

# # 1.0 Initial Data Exploration - Iris Dataset
# 
# **Author:** Joel G Martinez (jgm)  
# **Date:** 2025-10-16  
# **Purpose:** Initial exploratory data analysis of the Iris dataset
# 
# ## Objectives
# 1. Load and inspect the iris dataset
# 2. Check data quality (missing values, duplicates, data types)
# 3. Explore basic statistics and distributions
# 4. Visualize feature relationships
# 5. Analyze class distribution and balance

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configure plotting
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
get_ipython().run_line_magic('matplotlib', 'inline')

# Display settings
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)


# Import project config
import sys
sys.path.append('..')
from iris.config import RAW_DATA_DIR, FIGURES_DIR


# ## 1. Load Data

# Load the iris dataset
data_path = RAW_DATA_DIR / 'iris.csv'
df = pd.read_csv(data_path)

print(f"Dataset loaded from: {data_path}")
print(f"Shape: {df.shape}")
df.head()


# ## 2. Data Quality Check

# Basic info
print("Dataset Info:")
print("=" * 50)
df.info()


# Check for missing values
print("Missing Values:")
print("=" * 50)
missing = df.isnull().sum()
print(missing)
print(f"\nTotal missing values: {missing.sum()}")


# Check for duplicates
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")

if duplicates > 0:
    print("\nDuplicate rows:")
    print(df[df.duplicated(keep=False)].sort_values(by=df.columns.tolist()))


# Check for empty strings or whitespace-only values
print("Checking for empty/whitespace values in species column:")
empty_species = df['species'].str.strip().eq('').sum() if df['species'].dtype == 'object' else 0
print(f"Empty species values: {empty_species}")


# ## 3. Basic Statistics

# Descriptive statistics for numerical features
print("Descriptive Statistics:")
print("=" * 50)
df.describe()


# Class distribution
print("Species Distribution:")
print("=" * 50)
species_counts = df['species'].value_counts()
print(species_counts)
print(f"\nClass Balance: {species_counts.min() / species_counts.max() * 100:.1f}%")


# ## 4. Data Visualization

# Species distribution bar plot
fig, ax = plt.subplots(figsize=(10, 6))
species_counts.plot(kind='bar', ax=ax)
ax.set_title('Species Distribution', fontsize=16, fontweight='bold')
ax.set_xlabel('Species', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()


# Distribution of features
feature_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
axes = axes.ravel()

for idx, col in enumerate(feature_cols):
    axes[idx].hist(df[col], bins=20, edgecolor='black', alpha=0.7)
    axes[idx].set_title(f'Distribution of {col.replace("_", " ").title()}', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel(col.replace('_', ' ').title(), fontsize=10)
    axes[idx].set_ylabel('Frequency', fontsize=10)

plt.tight_layout()
plt.show()


# Box plots by species
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
axes = axes.ravel()

for idx, col in enumerate(feature_cols):
    df.boxplot(column=col, by='species', ax=axes[idx])
    axes[idx].set_title(f'{col.replace("_", " ").title()} by Species', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Species', fontsize=10)
    axes[idx].set_ylabel(col.replace('_', ' ').title(), fontsize=10)

plt.suptitle('')  # Remove the automatic title
plt.tight_layout()
plt.show()


# Correlation matrix
corr_matrix = df[feature_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, linewidths=1, ax=ax)
ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

print("\nCorrelation Matrix:")
print(corr_matrix)


# Pairplot for feature relationships
sns.pairplot(df, hue='species', diag_kind='kde', height=2.5)
plt.suptitle('Pairwise Feature Relationships by Species', y=1.02, fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()


# ## 5. Feature Analysis

# Statistics by species
print("Feature Statistics by Species:")
print("=" * 80)
for species in df['species'].unique():
    print(f"\n{species.upper()}:")
    print("-" * 80)
    print(df[df['species'] == species][feature_cols].describe())


# Violin plots for better distribution visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
axes = axes.ravel()

for idx, col in enumerate(feature_cols):
    sns.violinplot(data=df, x='species', y=col, ax=axes[idx])
    axes[idx].set_title(f'{col.replace("_", " ").title()} Distribution by Species', 
                       fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Species', fontsize=10)
    axes[idx].set_ylabel(col.replace('_', ' ').title(), fontsize=10)
    axes[idx].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()


# ## 6. Key Findings & Observations
# 
# ### Summary
# *(Add your observations here after running the analysis)*
# 
# 1. **Data Quality:**
#    - 
# 
# 2. **Class Distribution:**
#    - 
# 
# 3. **Feature Characteristics:**
#    - 
# 
# 4. **Feature Relationships:**
#    - 
# 
# 5. **Recommendations for Modeling:**
#    - 

# ## Next Steps
# 
# 1. Create train/test split
# 2. Consider feature scaling/normalization
# 3. Build baseline classification model
# 4. Evaluate model performance



