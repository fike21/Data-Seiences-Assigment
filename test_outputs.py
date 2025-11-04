"""
Quick test script to show sample outputs from each phase.
Run this to see what each phase produces.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import DiabetesDataPipeline

def show_sample_outputs():
    """Demonstrate outputs from each phase."""
    
    print("="*80)
    print("SAMPLE OUTPUTS FROM EACH PHASE")
    print("="*80)
    print("\nThis script demonstrates what outputs you'll see from each phase.")
    print("Run the actual pipeline with: python src/pipeline.py\n")
    
    # Initialize pipeline
    pipeline = DiabetesDataPipeline()
    
    print("\n" + "="*80)
    print("To see actual outputs, run:")
    print("  python src/pipeline.py")
    print("\nOr run phases individually in Python or Jupyter notebook.")
    print("="*80)
    
    print("\n📋 Expected Output Files:")
    print("\n1. DATA FILES (in data/processed/):")
    print("   - diabetes_cleaned.csv")
    print("   - diabetes_transformed.csv")
    print("   - diabetes_balanced_final.csv")
    print("   - diabetes_final_processed.csv")
    
    print("\n2. REPORT FILES (in reports/):")
    print("   - initial_assessment_report.json")
    print("   - pipeline_log.json")
    print("   - missing_matrix.png")
    print("   - missing_bar.png")
    print("   - missing_heatmap.png")
    print("   - correlation_matrix.png")
    print("   - pca_variance.png")
    print("   - pca_optimal_components.png")
    print("   - class_distribution.png")
    print("   - balance_comparison.png")
    
    print("\n📊 Console Output Summary:")
    print("\nPhase 1: Shows dataset info, missing values, class distribution")
    print("Phase 2: Shows cleaning steps, imputation, outlier handling")
    print("Phase 3: Shows feature engineering, encoding, scaling comparison")
    print("Phase 4: Shows correlation analysis, feature selection, PCA")
    print("Phase 5: Shows class distribution, balancing results")
    
    print("\n✅ For detailed expected outputs, see EXPECTED_OUTPUTS.md")
    print("="*80)

if __name__ == "__main__":
    show_sample_outputs()


