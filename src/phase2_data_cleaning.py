"""
Phase 2: Data Cleaning
Handles missing values, outliers, and data inconsistencies.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from src.utils import print_section, save_dataframe, load_config


class DataCleaner:
    """Class for cleaning diabetes dataset."""
    
    def __init__(self, data: pd.DataFrame, config: Dict = None):
        """Initialize with data and configuration."""
        if config is None:
            config = load_config()
        self.config = config
        self.data = data.copy()
        self.cleaning_log = []
        
    def identify_impossible_zeros(self) -> pd.DataFrame:
        """Identify and convert impossible zeros to NaN."""
        print_section("Identifying Impossible Zeros")
        
        zero_impossible = self.config['data'].get('zero_impossible_features', [])
        
        for col in zero_impossible:
            if col in self.data.columns:
                zero_count = (self.data[col] == 0).sum()
                if zero_count > 0:
                    print(f"  {col}: Converting {zero_count} zeros to NaN")
                    self.data[col] = self.data[col].replace(0, np.nan)
                    self.cleaning_log.append({
                        'step': 'impossible_zeros',
                        'column': col,
                        'zeros_converted': int(zero_count)
                    })
        
        print("✅ Impossible zeros identified and converted to NaN")
        return self.data
    
    def analyze_missing_patterns(self):
        """Analyze missing value patterns."""
        print_section("Missing Value Pattern Analysis")
        
        missing_count = self.data.isnull().sum()
        missing_pct = (missing_count / len(self.data)) * 100
        
        missing_analysis = pd.DataFrame({
            'Column': missing_count.index,
            'Missing_Count': missing_count.values,
            'Percentage': missing_pct.values
        }).sort_values('Missing_Count', ascending=False)
        
        missing_analysis = missing_analysis[missing_analysis['Missing_Count'] > 0]
        
        print("Missing Values Summary:")
        print(missing_analysis.to_string(index=False))
        
        # Document missing percentages
        print("\n📊 Missing Value Percentages:")
        for _, row in missing_analysis.iterrows():
            print(f"  {row['Column']}: {row['Percentage']:.2f}%")
        
        self.cleaning_log.append({
            'step': 'missing_pattern_analysis',
            'missing_by_column': missing_analysis.to_dict('records')
        })
        
        return missing_analysis
    
    def impute_missing_values(self, strategy: Optional[str] = None):
        """Impute missing values based on strategy."""
        print_section("Missing Value Imputation")
        
        if strategy is None:
            strategy_config = self.config['preprocessing']['missing_value_strategy']
            num_strategy = strategy_config.get('numerical', 'median')
            cat_strategy = strategy_config.get('categorical', 'mode')
        else:
            num_strategy = strategy
            cat_strategy = 'mode'
        
        # Impute numerical columns
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if self.data[col].isnull().sum() > 0:
                if num_strategy == 'median':
                    fill_value = self.data[col].median()
                elif num_strategy == 'mean':
                    fill_value = self.data[col].mean()
                elif num_strategy == 'mode':
                    fill_value = self.data[col].mode()[0] if len(self.data[col].mode()) > 0 else 0
                else:
                    fill_value = self.data[col].median()
                
                missing_before = self.data[col].isnull().sum()
                self.data[col] = self.data[col].fillna(fill_value)
                
                print(f"  {col}: Imputed {missing_before} values using {num_strategy} = {fill_value:.2f}")
                
                self.cleaning_log.append({
                    'step': 'imputation',
                    'column': col,
                    'method': num_strategy,
                    'fill_value': float(fill_value) if pd.notna(fill_value) else None,
                    'imputed_count': int(missing_before)
                })
        
        # Impute categorical columns
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if self.data[col].isnull().sum() > 0:
                fill_value = self.data[col].mode()[0] if len(self.data[col].mode()) > 0 else 'unknown'
                missing_before = self.data[col].isnull().sum()
                self.data[col] = self.data[col].fillna(fill_value)
                
                print(f"  {col}: Imputed {missing_before} values using mode = {fill_value}")
                
                self.cleaning_log.append({
                    'step': 'imputation',
                    'column': col,
                    'method': cat_strategy,
                    'fill_value': str(fill_value),
                    'imputed_count': int(missing_before)
                })
        
        print("✅ Missing values imputed")
        return self.data
    
    def detect_outliers_iqr(self, column: str) -> np.ndarray:
        """Detect outliers using IQR method."""
        Q1 = self.data[column].quantile(0.25)
        Q3 = self.data[column].quantile(0.75)
        IQR = Q3 - Q1
        
        threshold = self.config['preprocessing'].get('outlier_threshold', 1.5)
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        outliers = (self.data[column] < lower_bound) | (self.data[column] > upper_bound)
        return outliers
    
    def detect_outliers_zscore(self, column: str, threshold: float = 3.0) -> np.ndarray:
        """Detect outliers using Z-score method."""
        z_scores = np.abs(stats.zscore(self.data[column]))
        outliers = z_scores > threshold
        return outliers
    
    def analyze_outliers(self):
        """Analyze outliers in the dataset."""
        print_section("Outlier Analysis")
        
        method = self.config['preprocessing'].get('outlier_method', 'iqr')
        outlier_summary = {}
        
        # Exclude target column from outlier analysis
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        target_col = self.config['data'].get('target_column', 'Class')
        if target_col in numeric_cols:
            numeric_cols = numeric_cols.drop(target_col)
        
        for col in numeric_cols:
            if method == 'iqr':
                outliers = self.detect_outliers_iqr(col)
            elif method == 'zscore':
                outliers = self.detect_outliers_zscore(col)
            else:
                outliers = self.detect_outliers_iqr(col)
            
            outlier_count = outliers.sum()
            outlier_pct = (outlier_count / len(self.data)) * 100
            
            if outlier_count > 0:
                outlier_summary[col] = {
                    'count': int(outlier_count),
                    'percentage': float(outlier_pct),
                    'method': method
                }
                print(f"  {col}: {outlier_count} outliers ({outlier_pct:.2f}%)")
        
        self.cleaning_log.append({
            'step': 'outlier_analysis',
            'method': method,
            'outliers_by_column': outlier_summary
        })
        
        return outlier_summary
    
    def handle_outliers(self, method: str = 'clip'):
        """Handle outliers by clipping or removing."""
        print_section(f"Outlier Treatment (Method: {method})")
        
        detection_method = self.config['preprocessing'].get('outlier_method', 'iqr')
        
        # Exclude target column
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        target_col = self.config['data'].get('target_column', 'Class')
        if target_col in numeric_cols:
            numeric_cols = numeric_cols.drop(target_col)
        
        for col in numeric_cols:
            if detection_method == 'iqr':
                outliers = self.detect_outliers_iqr(col)
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                threshold = self.config['preprocessing'].get('outlier_threshold', 1.5)
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
            elif detection_method == 'zscore':
                outliers = self.detect_outliers_zscore(col)
                lower_bound = self.data[col].mean() - 3 * self.data[col].std()
                upper_bound = self.data[col].mean() + 3 * self.data[col].std()
            else:
                outliers = self.detect_outliers_iqr(col)
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                threshold = self.config['preprocessing'].get('outlier_threshold', 1.5)
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
            
            outlier_count = outliers.sum()
            
            if outlier_count > 0:
                if method == 'clip':
                    # Clip outliers to bounds
                    self.data[col] = self.data[col].clip(lower=lower_bound, upper=upper_bound)
                    print(f"  {col}: Clipped {outlier_count} outliers to [{lower_bound:.2f}, {upper_bound:.2f}]")
                elif method == 'remove':
                    # Remove rows with outliers
                    self.data = self.data[~outliers]
                    print(f"  {col}: Removed {outlier_count} outlier rows")
                
                self.cleaning_log.append({
                    'step': 'outlier_treatment',
                    'column': col,
                    'method': method,
                    'outliers_treated': int(outlier_count),
                    'bounds': [float(lower_bound), float(upper_bound)]
                })
        
        print(f"✅ Outliers handled using {method} method")
        return self.data
    
    def justify_outlier_handling(self):
        """Provide justification for outlier handling decisions."""
        print_section("Outlier Handling Justification")
        
        justification = """
        Outlier Handling Strategy:
        
        1. Method: IQR (Interquartile Range) with 1.5x multiplier
           - More robust to outliers than mean/std methods
           - Preserves data distribution better than Z-score
        
        2. Treatment: Clipping (winsorization)
           - Preserves sample size
           - Maintains data structure for medical datasets
           - Prevents extreme values from skewing models
        
        3. Medical Context:
           - Some "outliers" may be legitimate extreme cases
           - Removing could eliminate important clinical information
           - Clipping to reasonable bounds is safer than deletion
        """
        
        print(justification)
        self.cleaning_log.append({
            'step': 'outlier_justification',
            'justification': justification
        })
    
    def run_cleaning_pipeline(self, save_cleaned: bool = True) -> pd.DataFrame:
        """Run complete data cleaning pipeline."""
        print_section("PHASE 2: DATA CLEANING")
        
        print(f"Initial shape: {self.data.shape}")
        
        # Step 1: Identify impossible zeros
        self.identify_impossible_zeros()
        
        # Step 2: Analyze missing patterns
        self.analyze_missing_patterns()
        
        # Step 3: Impute missing values
        self.impute_missing_values()
        
        # Step 4: Analyze outliers
        self.analyze_outliers()
        
        # Step 5: Justify and handle outliers
        self.justify_outlier_handling()
        self.handle_outliers(method='clip')
        
        print(f"\nFinal shape: {self.data.shape}")
        print("✅ Phase 2 Complete: Data Cleaning")
        
        # Save cleaned data
        if save_cleaned:
            output_path = f"{self.config['data']['output_dir']}/diabetes_cleaned.csv"
            save_dataframe(self.data, output_path)
        
        return self.data
    
    def get_cleaning_log(self) -> list:
        """Get cleaning operations log."""
        return self.cleaning_log




