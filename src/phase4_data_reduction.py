"""
Phase 4: Data Reduction
Feature selection and dimensionality reduction using PCA.
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif
from sklearn.decomposition import PCA
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from src.utils import print_section, save_dataframe, load_config, create_output_dir


class DataReducer:
    """Class for feature selection and dimensionality reduction."""
    
    def __init__(self, data: pd.DataFrame, target: pd.Series, config: Dict = None):
        """Initialize with data, target, and configuration."""
        if config is None:
            config = load_config()
        self.config = config
        self.data = data.copy()
        self.target = target.copy()
        self.reduction_log = []
        self.selected_features = []
        self.pca_model = None
        
    def analyze_correlation_matrix(self):
        """Analyze correlation matrix for feature selection."""
        print_section("Correlation Matrix Analysis")
        
        # Get numerical features (excluding target)
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        # Calculate correlation matrix
        corr_matrix = self.data[numeric_cols].corr()
        
        # Find highly correlated feature pairs
        threshold = self.config['feature_selection'].get('correlation_threshold', 0.8)
        high_corr_pairs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > threshold:
                    high_corr_pairs.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': float(corr_val)
                    })
        
        print(f"Correlation Matrix Shape: {corr_matrix.shape}")
        print(f"\nHighly Correlated Pairs (|correlation| > {threshold}):")
        if high_corr_pairs:
            for pair in high_corr_pairs:
                print(f"  {pair['feature1']} <-> {pair['feature2']}: {pair['correlation']:.3f}")
        else:
            print("  No highly correlated pairs found")
        
        # Visualize correlation matrix
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        
        reports_dir = self.config.get('output', {}).get('reports_dir', 'reports')
        create_output_dir(reports_dir)
        plt.savefig(f"{reports_dir}/correlation_matrix.png", dpi=300, bbox_inches='tight')
        print(f"✅ Correlation matrix saved to {reports_dir}/correlation_matrix.png")
        plt.close()
        
        self.reduction_log.append({
            'step': 'correlation_analysis',
            'correlation_matrix_shape': corr_matrix.shape,
            'high_correlation_pairs': high_corr_pairs,
            'threshold': threshold
        })
        
        return corr_matrix, high_corr_pairs
    
    def select_k_best_features(self, k: Optional[int] = None):
        """Select k best features using mutual information."""
        print_section("SelectKBest Feature Selection")
        
        if k is None:
            k = self.config['feature_selection'].get('k_best_features', 10)
        
        # Get numerical features
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        # Use mutual information for feature selection
        score_func = self.config['feature_selection'].get('score_func', 'mutual_info_classif')
        if score_func == 'mutual_info_classif':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
        else:
            selector = SelectKBest(score_func=f_classif, k=k)
        
        # Fit selector
        X_selected = selector.fit_transform(self.data[numeric_cols], self.target)
        
        # Get selected feature names
        selected_mask = selector.get_support()
        selected_features = numeric_cols[selected_mask].tolist()
        feature_scores = dict(zip(numeric_cols, selector.scores_))
        
        print(f"Selected {len(selected_features)} features out of {len(numeric_cols)}:")
        print("\nFeature Scores (sorted):")
        sorted_scores = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        for feature, score in sorted_scores:
            marker = "✓" if feature in selected_features else " "
            print(f"  {marker} {feature}: {score:.4f}")
        
        self.selected_features = selected_features
        self.reduction_log.append({
            'step': 'selectkbest',
            'k': k,
            'selected_features': selected_features,
            'feature_scores': feature_scores,
            'score_function': score_func
        })
        
        # Create dataframe with selected features
        selected_data = self.data[selected_features].copy()
        
        return selected_data, selector
    
    def perform_pca(self, n_components: Optional[int] = None, variance_threshold: float = 0.95):
        """Perform Principal Component Analysis."""
        print_section("Principal Component Analysis (PCA)")
        
        # Determine number of components
        if n_components is None:
            n_components_config = self.config['dimensionality_reduction'].get('n_components')
            if n_components_config is None:
                # Auto-determine based on variance explained
                use_variance = True
                variance_threshold = self.config['dimensionality_reduction'].get(
                    'variance_explained_threshold', 0.95)
            else:
                use_variance = False
                n_components = n_components_config
        else:
            use_variance = False
        
        # Get numerical features
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        X = self.data[numeric_cols]
        
        # Fit PCA
        if use_variance:
            # Start with all components to find variance explained
            pca_full = PCA()
            pca_full.fit(X)
            
            # Find number of components for desired variance
            cumsum_variance = np.cumsum(pca_full.explained_variance_ratio_)
            n_components = np.argmax(cumsum_variance >= variance_threshold) + 1
            print(f"Components needed for {variance_threshold*100}% variance: {n_components}")
        
        self.pca_model = PCA(n_components=n_components)
        X_pca = self.pca_model.fit_transform(X)
        
        # Calculate variance explained
        explained_variance = self.pca_model.explained_variance_ratio_
        cumsum_variance = np.cumsum(explained_variance)
        
        print(f"\nPCA Results:")
        print(f"  Original features: {X.shape[1]}")
        print(f"  PCA components: {n_components}")
        print(f"  Variance explained by each component:")
        for i, var in enumerate(explained_variance):
            print(f"    PC{i+1}: {var*100:.2f}%")
        print(f"  Cumulative variance: {cumsum_variance[-1]*100:.2f}%")
        
        # Visualize variance explained
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.bar(range(1, len(explained_variance) + 1), explained_variance * 100)
        plt.xlabel('Principal Component')
        plt.ylabel('Variance Explained (%)')
        plt.title('Variance Explained by Each Component')
        plt.grid(alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(range(1, len(cumsum_variance) + 1), cumsum_variance * 100, marker='o')
        plt.axhline(y=variance_threshold * 100, color='r', linestyle='--', 
                   label=f'{variance_threshold*100}% threshold')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Variance Explained (%)')
        plt.title('Cumulative Variance Explained')
        plt.legend()
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        
        reports_dir = self.config.get('output', {}).get('reports_dir', 'reports')
        create_output_dir(reports_dir)
        plt.savefig(f"{reports_dir}/pca_variance.png", dpi=300, bbox_inches='tight')
        print(f"✅ PCA variance plot saved to {reports_dir}/pca_variance.png")
        plt.close()
        
        # Create dataframe with PCA components
        pca_columns = [f'PC{i+1}' for i in range(n_components)]
        pca_df = pd.DataFrame(X_pca, columns=pca_columns, index=self.data.index)
        
        self.reduction_log.append({
            'step': 'pca',
            'n_components': n_components,
            'variance_explained': explained_variance.tolist(),
            'cumulative_variance': cumsum_variance.tolist(),
            'total_variance': float(cumsum_variance[-1])
        })
        
        return pca_df, self.pca_model
    
    def determine_optimal_components(self):
        """Determine optimal number of PCA components."""
        print_section("Determining Optimal PCA Components")
        
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        X = self.data[numeric_cols]
        
        # Fit PCA with all components
        pca_full = PCA()
        pca_full.fit(X)
        
        explained_variance = pca_full.explained_variance_ratio_
        cumsum_variance = np.cumsum(explained_variance)
        
        # Common thresholds
        thresholds = [0.90, 0.95, 0.99]
        
        print("Optimal Components Analysis:")
        for threshold in thresholds:
            n_components = np.argmax(cumsum_variance >= threshold) + 1
            variance = cumsum_variance[n_components - 1]
            print(f"  {threshold*100}% variance: {n_components} components "
                  f"({variance*100:.2f}% explained)")
        
        # Elbow method visualization
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(cumsum_variance) + 1), cumsum_variance * 100, marker='o')
        for threshold in thresholds:
            n_comp = np.argmax(cumsum_variance >= threshold) + 1
            plt.axvline(x=n_comp, color='r', linestyle='--', alpha=0.5)
            plt.axhline(y=threshold * 100, color='r', linestyle='--', alpha=0.5,
                       label=f'{threshold*100}% threshold')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Variance Explained (%)')
        plt.title('Optimal Number of PCA Components')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        reports_dir = self.config.get('output', {}).get('reports_dir', 'reports')
        create_output_dir(reports_dir)
        plt.savefig(f"{reports_dir}/pca_optimal_components.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        return n_components
    
    def run_reduction_pipeline(self, use_feature_selection: bool = True, 
                              use_pca: bool = False) -> Tuple[pd.DataFrame, pd.Series]:
        """Run complete data reduction pipeline."""
        print_section("PHASE 4: DATA REDUCTION")
        
        print(f"Initial shape: {self.data.shape}")
        
        # Step 1: Correlation analysis
        if self.config['feature_selection'].get('use_correlation_analysis', True):
            corr_matrix, high_corr_pairs = self.analyze_correlation_matrix()
        
        # Step 2: Feature selection
        if use_feature_selection and self.config['feature_selection'].get('use_selectkbest', True):
            selected_data, selector = self.select_k_best_features()
            self.data = selected_data
            print(f"After feature selection: {self.data.shape}")
        
        # Step 3: Dimensionality reduction (PCA)
        if use_pca and self.config['dimensionality_reduction'].get('use_pca', True):
            # Determine optimal components first
            optimal_n = self.determine_optimal_components()
            
            # Apply PCA
            pca_data, pca_model = self.perform_pca(n_components=optimal_n)
            
            # Optionally replace data with PCA components
            # For this project, we'll keep both options
            self.data = pca_data
            print(f"After PCA: {self.data.shape}")
        
        print(f"\nFinal shape: {self.data.shape}")
        print("✅ Phase 4 Complete: Data Reduction")
        
        return self.data, self.target
    
    def get_reduction_log(self) -> list:
        """Get reduction operations log."""
        return self.reduction_log
    
    def get_pca_model(self):
        """Get fitted PCA model."""
        return self.pca_model



