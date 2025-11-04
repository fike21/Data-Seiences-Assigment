"""
Main Pipeline Script
Runs all 5 phases of the diabetes prediction data preparation project.
"""

import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.phase1_data_exploration import DataExplorer
from src.phase2_data_cleaning import DataCleaner
from src.phase3_data_transformation import DataTransformer
from src.phase4_data_reduction import DataReducer
from src.phase5_data_imbalance import ImbalanceHandler
from src.utils import load_config, print_section, create_output_dir, save_dataframe
import json


class DiabetesDataPipeline:
    """Main pipeline class for diabetes data preparation."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize pipeline with configuration."""
        self.config = load_config("config.yaml")
        self.data = None
        self.X = None
        self.y = None
        self.final_data = None
        self.pipeline_log = {}
        
        # Create output directories
        create_output_dir(self.config['data']['output_dir'])
        create_output_dir(self.config.get('output', {}).get('reports_dir', 'reports'))
        create_output_dir(self.config.get('output', {}).get('models_dir', 'models'))
    
    def run_phase1(self):
        """Run Phase 1: Data Collection & Understanding."""
        print("\n" + "="*80)
        print("PHASE 1: DATA COLLECTION & UNDERSTANDING")
        print("="*80 + "\n")
        
        explorer = DataExplorer(self.config)
        self.data = explorer.run_full_exploration(
            save_reports=self.config.get('output', {}).get('save_reports', True)
        )
        
        self.pipeline_log['phase1'] = explorer.assessment_report
        return self.data
    
    def run_phase2(self):
        """Run Phase 2: Data Cleaning."""
        if self.data is None:
            raise ValueError("Run Phase 1 first!")
        
        print("\n" + "="*80)
        print("PHASE 2: DATA CLEANING")
        print("="*80 + "\n")
        
        cleaner = DataCleaner(self.data, self.config)
        self.data = cleaner.run_cleaning_pipeline(
            save_cleaned=self.config.get('output', {}).get('save_cleaned_data', True)
        )
        
        self.pipeline_log['phase2'] = cleaner.get_cleaning_log()
        return self.data
    
    def run_phase3(self):
        """Run Phase 3: Data Transformation."""
        if self.data is None:
            raise ValueError("Run Phase 2 first!")
        
        print("\n" + "="*80)
        print("PHASE 3: DATA TRANSFORMATION")
        print("="*80 + "\n")
        
        transformer = DataTransformer(self.data, self.config)
        self.data = transformer.run_transformation_pipeline(
            save_processed=self.config.get('output', {}).get('save_processed_data', True)
        )
        
        self.pipeline_log['phase3'] = transformer.get_transformation_log()
        return self.data
    
    def run_phase4(self):
        """Run Phase 4: Data Reduction."""
        if self.data is None:
            raise ValueError("Run Phase 3 first!")
        
        print("\n" + "="*80)
        print("PHASE 4: DATA REDUCTION")
        print("="*80 + "\n")
        
        # Separate features and target
        target_col = self.config['data']['target_column']
        self.y = self.data[target_col]
        self.X = self.data.drop(columns=[target_col])
        
        # Check if feature selection and PCA are enabled
        use_feature_selection = self.config['feature_selection'].get('use_selectkbest', True)
        use_pca = self.config['dimensionality_reduction'].get('use_pca', True)
        
        reducer = DataReducer(self.X, self.y, self.config)
        self.X, self.y = reducer.run_reduction_pipeline(
            use_feature_selection=use_feature_selection,
            use_pca=use_pca
        )
        
        # Recombine for consistency (optional - may keep separate)
        self.data = pd.concat([self.X, self.y], axis=1)
        
        self.pipeline_log['phase4'] = reducer.get_reduction_log()
        return self.X, self.y
    
    def run_phase5(self):
        """Run Phase 5: Data Imbalance Handling."""
        if self.X is None or self.y is None:
            raise ValueError("Run Phase 4 first!")
        
        print("\n" + "="*80)
        print("PHASE 5: DATA IMBALANCE HANDLING")
        print("="*80 + "\n")
        
        handler = ImbalanceHandler(self.X, self.y, self.config)
        self.X, self.y = handler.run_imbalance_pipeline()
        
        # Final balanced dataset
        self.final_data = pd.concat([self.X, self.y], axis=1)
        
        self.pipeline_log['phase5'] = handler.get_imbalance_log()
        return self.X, self.y
    
    def run_complete_pipeline(self):
        """Run all phases sequentially."""
        print_section("DIABETES PREDICTION DATA PREPARATION PIPELINE")
        print("Starting complete data preparation pipeline...\n")
        
        try:
            # Phase 1: Exploration
            self.run_phase1()
            
            # Phase 2: Cleaning
            self.run_phase2()
            
            # Phase 3: Transformation
            self.run_phase3()
            
            # Phase 4: Reduction
            self.run_phase4()
            
            # Phase 5: Imbalance Handling
            self.run_phase5()
            
            # Save final dataset
            final_output_path = f"{self.config['data']['output_dir']}/diabetes_final_processed.csv"
            save_dataframe(self.final_data, final_output_path)
            
            # Save pipeline log
            self.save_pipeline_log()
            
            print_section("PIPELINE COMPLETE")
            print("✅ All phases completed successfully!")
            print(f"\nFinal dataset shape: {self.final_data.shape}")
            print(f"Final dataset saved to: {final_output_path}")
            print(f"\n📊 Summary:")
            print(f"  - Original features processed")
            print(f"  - Missing values handled")
            print(f"  - Outliers treated")
            print(f"  - Features engineered and transformed")
            print(f"  - Data balanced")
            print(f"  - Ready for model training")
            
            return self.final_data
            
        except Exception as e:
            print(f"\n❌ Pipeline Error: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def save_pipeline_log(self):
        """Save complete pipeline log."""
        log_path = f"{self.config.get('output', {}).get('reports_dir', 'reports')}/pipeline_log.json"
        with open(log_path, 'w') as f:
            json.dump(self.pipeline_log, f, indent=4, default=str)
        print(f"✅ Pipeline log saved to {log_path}")


def main():
    """Main function to run the pipeline."""
    pipeline = DiabetesDataPipeline()
    final_data = pipeline.run_complete_pipeline()
    return final_data


if __name__ == "__main__":
    main()



