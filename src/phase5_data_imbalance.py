"""
Phase 5: Data Imbalance Handling
Analyze and handle class imbalance in the target variable.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTEENN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from src.utils import print_section, save_dataframe, load_config, create_output_dir


class ImbalanceHandler:
    """Class for handling class imbalance."""
    
    def __init__(self, X: pd.DataFrame, y: pd.Series, config: Dict = None):
        """Initialize with features, target, and configuration."""
        if config is None:
            config = load_config()
        self.config = config
        self.X = X.copy()
        self.y = y.copy()
        self.X_resampled = None
        self.y_resampled = None
        self.imbalance_log = []
        self.sampler = None
        
    def analyze_class_distribution(self):
        """Analyze target class distribution."""
        print_section("Class Distribution Analysis")
        
        # Count classes
        class_counts = self.y.value_counts().sort_index()
        class_percentages = self.y.value_counts(normalize=True).sort_index() * 100
        
        print("Class Distribution:")
        print("-" * 50)
        for class_val in class_counts.index:
            print(f"  Class {class_val}: {class_counts[class_val]} samples "
                  f"({class_percentages[class_val]:.2f}%)")
        
        # Calculate imbalance ratio
        if len(class_counts) == 2:
            majority_class = class_counts.max()
            minority_class = class_counts.min()
            imbalance_ratio = majority_class / minority_class
            
            print(f"\nImbalance Ratio: {imbalance_ratio:.2f}:1")
            print(f"  (Majority class has {imbalance_ratio:.2f}x more samples than minority)")
        
        # Visualize distribution
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        class_counts.plot(kind='bar', color=['skyblue', 'salmon'])
        plt.title('Class Distribution (Count)')
        plt.xlabel('Class')
        plt.ylabel('Count')
        plt.xticks(rotation=0)
        
        plt.subplot(1, 2, 2)
        class_percentages.plot(kind='bar', color=['skyblue', 'salmon'])
        plt.title('Class Distribution (Percentage)')
        plt.xlabel('Class')
        plt.ylabel('Percentage (%)')
        plt.xticks(rotation=0)
        
        plt.tight_layout()
        
        reports_dir = self.config.get('output', {}).get('reports_dir', 'reports')
        create_output_dir(reports_dir)
        plt.savefig(f"{reports_dir}/class_distribution.png", dpi=300, bbox_inches='tight')
        print(f"\n✅ Distribution plot saved to {reports_dir}/class_distribution.png")
        plt.close()
        
        self.imbalance_log.append({
            'step': 'distribution_analysis',
            'class_counts': class_counts.to_dict(),
            'class_percentages': class_percentages.to_dict(),
            'imbalance_ratio': float(imbalance_ratio) if len(class_counts) == 2 else None
        })
        
        return class_counts, imbalance_ratio if len(class_counts) == 2 else None
    
    def apply_smote(self, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply SMOTE (Synthetic Minority Oversampling Technique)."""
        print_section("Applying SMOTE")
        
        print(f"Before SMOTE:")
        print(f"  Class distribution: {self.y.value_counts().to_dict()}")
        print(f"  Total samples: {len(self.y)}")
        
        smote = SMOTE(random_state=random_state)
        X_resampled, y_resampled = smote.fit_resample(self.X, self.y)
        
        self.X_resampled = pd.DataFrame(X_resampled, columns=self.X.columns)
        self.y_resampled = pd.Series(y_resampled)
        self.sampler = smote
        
        print(f"\nAfter SMOTE:")
        print(f"  Class distribution: {self.y_resampled.value_counts().to_dict()}")
        print(f"  Total samples: {len(self.y_resampled)}")
        print(f"  ✅ Dataset is now balanced")
        
        self.imbalance_log.append({
            'step': 'smote',
            'before_distribution': self.y.value_counts().to_dict(),
            'after_distribution': self.y_resampled.value_counts().to_dict(),
            'method': 'SMOTE'
        })
        
        return self.X_resampled, self.y_resampled
    
    def apply_adasyn(self, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply ADASYN (Adaptive Synthetic Sampling)."""
        print_section("Applying ADASYN")
        
        print(f"Before ADASYN:")
        print(f"  Class distribution: {self.y.value_counts().to_dict()}")
        
        adasyn = ADASYN(random_state=random_state)
        X_resampled, y_resampled = adasyn.fit_resample(self.X, self.y)
        
        self.X_resampled = pd.DataFrame(X_resampled, columns=self.X.columns)
        self.y_resampled = pd.Series(y_resampled)
        self.sampler = adasyn
        
        print(f"\nAfter ADASYN:")
        print(f"  Class distribution: {self.y_resampled.value_counts().to_dict()}")
        print(f"  ✅ Dataset is now balanced")
        
        return self.X_resampled, self.y_resampled
    
    def apply_smoteenn(self, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply SMOTE-ENN (SMOTE + Edited Nearest Neighbors)."""
        print_section("Applying SMOTE-ENN")
        
        print(f"Before SMOTE-ENN:")
        print(f"  Class distribution: {self.y.value_counts().to_dict()}")
        
        smoteenn = SMOTEENN(random_state=random_state)
        X_resampled, y_resampled = smoteenn.fit_resample(self.X, self.y)
        
        self.X_resampled = pd.DataFrame(X_resampled, columns=self.X.columns)
        self.y_resampled = pd.Series(y_resampled)
        self.sampler = smoteenn
        
        print(f"\nAfter SMOTE-ENN:")
        print(f"  Class distribution: {self.y_resampled.value_counts().to_dict()}")
        print(f"  ✅ Dataset balanced using SMOTE-ENN")
        
        return self.X_resampled, self.y_resampled
    
    def apply_random_oversample(self, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply random oversampling."""
        print_section("Applying Random Oversampling")
        
        print(f"Before Random Oversampling:")
        print(f"  Class distribution: {self.y.value_counts().to_dict()}")
        
        ros = RandomOverSampler(random_state=random_state)
        X_resampled, y_resampled = ros.fit_resample(self.X, self.y)
        
        self.X_resampled = pd.DataFrame(X_resampled, columns=self.X.columns)
        self.y_resampled = pd.Series(y_resampled)
        self.sampler = ros
        
        print(f"\nAfter Random Oversampling:")
        print(f"  Class distribution: {self.y_resampled.value_counts().to_dict()}")
        print(f"  ✅ Dataset is now balanced")
        
        return self.X_resampled, self.y_resampled
    
    def apply_random_undersample(self, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply random undersampling."""
        print_section("Applying Random Undersampling")
        
        print(f"Before Random Undersampling:")
        print(f"  Class distribution: {self.y.value_counts().to_dict()}")
        
        rus = RandomUnderSampler(random_state=random_state)
        X_resampled, y_resampled = rus.fit_resample(self.X, self.y)
        
        self.X_resampled = pd.DataFrame(X_resampled, columns=self.X.columns)
        self.y_resampled = pd.Series(y_resampled)
        self.sampler = rus
        
        print(f"\nAfter Random Undersampling:")
        print(f"  Class distribution: {self.y_resampled.value_counts().to_dict()}")
        print(f"  ⚠️  Dataset balanced but data loss occurred")
        
        return self.X_resampled, self.y_resampled
    
    def visualize_balance_comparison(self):
        """Visualize before and after balancing."""
        if self.X_resampled is None or self.y_resampled is None:
            print("⚠️  No resampled data available. Apply balancing method first.")
            return
        
        print_section("Balance Comparison Visualization")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Before
        before_counts = self.y.value_counts().sort_index()
        axes[0].bar(before_counts.index.astype(str), before_counts.values, 
                   color=['skyblue', 'salmon'])
        axes[0].set_title('Before Balancing')
        axes[0].set_xlabel('Class')
        axes[0].set_ylabel('Count')
        axes[0].set_xticks([0, 1])
        
        # After
        after_counts = self.y_resampled.value_counts().sort_index()
        axes[1].bar(after_counts.index.astype(str), after_counts.values, 
                   color=['skyblue', 'salmon'])
        axes[1].set_title('After Balancing')
        axes[1].set_xlabel('Class')
        axes[1].set_ylabel('Count')
        axes[1].set_xticks([0, 1])
        
        plt.tight_layout()
        
        reports_dir = self.config.get('output', {}).get('reports_dir', 'reports')
        create_output_dir(reports_dir)
        plt.savefig(f"{reports_dir}/balance_comparison.png", dpi=300, bbox_inches='tight')
        print(f"✅ Balance comparison saved to {reports_dir}/balance_comparison.png")
        plt.close()
    
    def run_imbalance_pipeline(self, method: Optional[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Run complete imbalance handling pipeline."""
        print_section("PHASE 5: DATA IMBALANCE HANDLING")
        
        # Step 1: Analyze class distribution
        class_counts, imbalance_ratio = self.analyze_class_distribution()
        
        # Step 2: Apply balancing technique
        if method is None:
            method = self.config['imbalance_handling'].get('method', 'smote')
        
        random_state = self.config['imbalance_handling'].get('random_state', 42)
        
        print(f"\nApplying balancing method: {method.upper()}")
        
        if method.lower() == 'smote':
            self.apply_smote(random_state=random_state)
        elif method.lower() == 'adasyn':
            self.apply_adasyn(random_state=random_state)
        elif method.lower() == 'smoteenn':
            self.apply_smoteenn(random_state=random_state)
        elif method.lower() == 'random_oversample':
            self.apply_random_oversample(random_state=random_state)
        elif method.lower() == 'random_undersample':
            self.apply_random_undersample(random_state=random_state)
        else:
            print(f"⚠️  Unknown method '{method}', using SMOTE")
            self.apply_smote(random_state=random_state)
        
        # Step 3: Visualize comparison
        self.visualize_balance_comparison()
        
        print("\n✅ Phase 5 Complete: Data Imbalance Handling")
        
        # Combine resampled data
        balanced_data = pd.concat([self.X_resampled, self.y_resampled], axis=1)
        
        # Save balanced data
        output_path = f"{self.config['data']['output_dir']}/diabetes_balanced_final.csv"
        save_dataframe(balanced_data, output_path)
        
        return self.X_resampled, self.y_resampled
    
    def get_imbalance_log(self) -> list:
        """Get imbalance handling operations log."""
        return self.imbalance_log



