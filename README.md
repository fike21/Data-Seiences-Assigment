# Diabetes Prediction Data Preparation Project

## Business Need Overview

Diabetes is a growing global health concern affecting millions worldwide. Early detection can significantly reduce complications and healthcare costs. However, medical datasets often contain inconsistencies, missing values, and measurement errors that compromise model reliability. This project addresses the critical need for clean, well-structured medical data to support accurate predictive analytics in healthcare.

## Project Structure

```
Data science Assigment/
├── config/
│   └── config.yaml              # Project configuration
├── data/
│   ├── diabetes.csv             # Raw input data
│   └── processed/               # Processed data outputs
├── models/                      # Saved models (future use)
├── notebooks/                   # Jupyter notebooks
│   └── example.ipynb           # Example pipeline notebook
├── reports/                     # Analysis reports and visualizations
├── src/                        # Source code
│   ├── __init__.py
│   ├── utils.py                # Utility functions
│   ├── phase1_data_exploration.py
│   ├── phase2_data_cleaning.py
│   ├── phase3_data_transformation.py
│   ├── phase4_data_reduction.py
│   ├── phase5_data_imbalance.py
│   └── pipeline.py             # Main pipeline script
├── tests/                      # Unit tests (future use)
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Dataset

### Features:
- **Pregnant**: Number of times pregnant
- **Glucose**: Plasma glucose concentration (mg/dL)
- **Diastolic_BP**: Diastolic blood pressure (mm Hg)
- **Skin_Fold**: Triceps skin fold thickness (mm)
- **Serum_Insulin**: 2-Hour serum insulin (mu U/ml)
- **BMI**: Body mass index (kg/m²)
- **Diabetes_Pedigree**: Diabetes pedigree function
- **Age**: Age in years
- **Class**: Target variable (0 = non-diabetic, 1 = diabetic)

### Data Challenges:
- Biological impossibilities (e.g., glucose = 0)
- Missing values disguised as zeros
- Class imbalance
- Feature correlations and multicollinearity

## Installation

1. **Clone or download the project**

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run Complete Pipeline

Run all phases sequentially:
```bash
python src/pipeline.py
```

### Option 2: Run Individual Phases

You can also run phases individually using Python:

```python
from src.pipeline import DiabetesDataPipeline

# Initialize pipeline
pipeline = DiabetesDataPipeline()

# Run individual phases
pipeline.run_phase1()  # Data exploration
pipeline.run_phase2()  # Data cleaning
pipeline.run_phase3()  # Data transformation
pipeline.run_phase4()  # Data reduction
pipeline.run_phase5()  # Imbalance handling
```

### Option 3: Use Jupyter Notebook

Open `notebooks/example.ipynb` for an interactive exploration of the pipeline.

## Pipeline Phases

### Phase 1: Data Collection & Understanding
- Load and explore the dataset
- Identify data quality issues
- Analyze missing values and impossible zeros
- Check data type inconsistencies
- Generate initial assessment report

**Output**: Initial data assessment report and visualizations

### Phase 2: Data Cleaning
- Convert impossible zeros to NaN
- Analyze missing value patterns
- Impute missing values (median for numerical, mode for categorical)
- Detect outliers using IQR method
- Handle outliers (clipping/winsorization)

**Output**: `data/processed/diabetes_cleaned.csv`

### Phase 3: Data Transformation
- Feature Engineering:
  - Age groups (young, middle-aged, senior, elderly)
  - BMI categories (underweight, normal, overweight, obese)
  - Glucose level categories
- Encoding:
  - Label encoding for ordinal categories
  - One-hot encoding option available
- Scaling:
  - StandardScaler vs MinMaxScaler comparison
  - Apply StandardScaler to numerical features

**Output**: `data/processed/diabetes_transformed.csv`

### Phase 4: Data Reduction
- Feature Selection:
  - Correlation matrix analysis
  - SelectKBest with mutual information
- Dimensionality Reduction:
  - PCA analysis
  - Variance explained visualization
  - Optimal component determination

**Output**: Reduced feature set ready for modeling

### Phase 5: Data Imbalance Handling
- Class distribution analysis
- Apply SMOTE (Synthetic Minority Oversampling Technique)
- Balance dataset
- Visualization of before/after balance

**Output**: `data/processed/diabetes_balanced_final.csv`

## Configuration

Edit `config/config.yaml` to customize:
- Data paths
- Preprocessing strategies
- Feature engineering parameters
- Scaling methods
- Feature selection settings
- PCA parameters
- Imbalance handling methods

## Outputs

### Processed Data Files:
- `data/processed/diabetes_cleaned.csv` - After cleaning
- `data/processed/diabetes_transformed.csv` - After transformation
- `data/processed/diabetes_balanced_final.csv` - Final balanced dataset
- `data/processed/diabetes_final_processed.csv` - Complete processed dataset

### Reports:
- `reports/initial_assessment_report.json` - Phase 1 assessment
- `reports/pipeline_log.json` - Complete pipeline log
- `reports/missing_matrix.png` - Missing values visualization
- `reports/correlation_matrix.png` - Feature correlations
- `reports/pca_variance.png` - PCA variance analysis
- `reports/class_distribution.png` - Class distribution
- `reports/balance_comparison.png` - Before/after balancing

## Expected Outcomes

1. ✅ **Completely cleaned and transformed diabetes dataset**
2. ✅ **Comprehensive documentation** of data quality issues and resolution strategies
3. ✅ **Performance comparison** showing improvement from raw to processed data
4. ✅ **Reusable data preprocessing pipeline** code
5. ✅ **Final dataset optimized** for machine learning model training

## Key Features

- **Modular Design**: Each phase is a separate module for easy customization
- **Comprehensive Logging**: All operations are logged for transparency
- **Visualization**: Rich visualizations for data understanding
- **Configurable**: YAML-based configuration for easy parameter tuning
- **Reproducible**: Deterministic results with random state control
- **Documented**: Extensive inline documentation

## Dependencies

- numpy==1.24.3
- pandas==2.0.3
- scikit-learn==1.3.0
- scipy==1.11.1
- matplotlib==3.7.2
- seaborn==0.12.2
- missingno==0.5.2
- imbalanced-learn==0.11.0
- jupyter==1.0.0
- ipykernel==6.25.2
- pyyaml==6.0.1

## Notes

- The pipeline handles column name mapping automatically (maps CSV columns to expected names)
- All random operations use a fixed random_state for reproducibility
- Missing value imputation uses median for numerical features (robust to outliers)
- Outlier handling uses clipping (winsorization) to preserve data points
- SMOTE is the default imbalance handling method (can be changed in config)

## Future Enhancements

- Model training and evaluation
- Hyperparameter tuning
- Cross-validation
- Feature importance analysis
- Automated report generation
- Unit tests

## License

This project is for educational purposes.

## Contact

For questions or issues, please refer to the project documentation or create an issue.

---

**Status**: ✅ Complete - Ready for model training



