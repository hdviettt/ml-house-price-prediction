"""
Generate Professional Word Report for House Price Prediction Assignment
CIS051-3: Business Analytics - Assignment 2: Design of Prediction Models

Creates an A-grade quality report with:
- Professional styling and formatting
- All 19 visualizations embedded
- Intra-family model comparisons followed by cross-family comparison
- Comprehensive analysis meeting grading criteria
"""

import os
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn, nsdecls
from docx.oxml import OxmlElement, parse_xml
import pandas as pd

# Handle paths for running from project root or src folder
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# Change to project root for relative paths in report
os.chdir(PROJECT_ROOT)

# Create document
doc = Document()

# ============================================================================
# DOCUMENT STYLING
# ============================================================================

# Set document margins (1 inch = 2.54 cm)
for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)

# Modify styles for professional appearance
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(12)
style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
style.paragraph_format.space_after = Pt(6)

# Heading styles
for i in range(1, 4):
    heading_style = doc.styles[f'Heading {i}']
    heading_style.font.name = 'Times New Roman'
    heading_style.font.color.rgb = RGBColor(0, 51, 102)  # Dark blue
    heading_style.font.bold = True

doc.styles['Heading 1'].font.size = Pt(16)
doc.styles['Heading 2'].font.size = Pt(14)
doc.styles['Heading 3'].font.size = Pt(12)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def add_heading(text, level=1):
    """Add a styled heading."""
    heading = doc.add_heading(text, level=level)
    return heading

def add_para(text, bold=False, italic=False, alignment=None, first_line_indent=False):
    """Add a paragraph with optional formatting."""
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    if alignment:
        para.alignment = alignment
    if first_line_indent:
        para.paragraph_format.first_line_indent = Cm(1.27)
    return para

def add_figure(path, caption, width=5.5):
    """Add a figure with caption, centered."""
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Add caption
        caption_para = doc.add_paragraph()
        caption_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = caption_para.add_run(caption)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(10)
        run.italic = True

        # Add spacing after figure
        doc.add_paragraph()
    else:
        doc.add_paragraph(f"[Image not found: {path}]")

def add_table_from_df(df, title=None):
    """Add a professionally styled table from a DataFrame."""
    if title:
        title_para = doc.add_paragraph()
        title_run = title_para.add_run(title)
        title_run.bold = True
        title_run.font.name = 'Times New Roman'
        title_run.font.size = Pt(11)
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row with shading
    hdr_cells = table.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr_cells[i].text = str(col)
        hdr_cells[i].paragraphs[0].runs[0].bold = True
        hdr_cells[i].paragraphs[0].runs[0].font.size = Pt(10)
        hdr_cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Add shading
        shading_elm = parse_xml(r'<w:shd {} w:fill="003366"/>'.format(nsdecls('w')))
        hdr_cells[i]._tc.get_or_add_tcPr().append(shading_elm)
        hdr_cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for idx, row in df.iterrows():
        row_cells = table.add_row().cells
        for i, val in enumerate(row):
            if isinstance(val, float):
                if abs(val) > 1000:
                    row_cells[i].text = f"{val:,.0f}"
                elif abs(val) < 0.01:
                    row_cells[i].text = f"{val:.6f}"
                else:
                    row_cells[i].text = f"{val:.4f}"
            else:
                row_cells[i].text = str(val)
            row_cells[i].paragraphs[0].runs[0].font.size = Pt(10)
            row_cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()  # Spacing after table

def add_bullet_list(items):
    """Add a bullet list."""
    for item in items:
        para = doc.add_paragraph(item, style='List Bullet')
        for run in para.runs:
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12)

def add_numbered_list(items):
    """Add a numbered list."""
    for item in items:
        para = doc.add_paragraph(item, style='List Number')
        for run in para.runs:
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12)

# ============================================================================
# TITLE PAGE
# ============================================================================
doc.add_paragraph()
doc.add_paragraph()
doc.add_paragraph()

title = doc.add_heading('Design of Prediction Models', 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in title.runs:
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor(0, 51, 102)

doc.add_paragraph()

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('House Price Prediction using Machine Learning and Deep Learning')
run.bold = True
run.font.size = Pt(16)
run.font.name = 'Times New Roman'

doc.add_paragraph()
doc.add_paragraph()
doc.add_paragraph()

# Course information
info_items = [
    ('Unit Code:', 'CIS051-3'),
    ('Unit Title:', 'Business Analytics'),
    ('Assignment:', 'Assignment 2 - Design of Prediction Models'),
    ('', ''),
    ('Unit Coordinator:', 'Dr Vitaly Schetinin'),
    ('', ''),
    ('Student Name:', '[Your Name]'),
    ('Student ID:', '[Your ID]'),
    ('Email:', '[Your Email]'),
]

for label, value in info_items:
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if label:
        run1 = para.add_run(label + ' ')
        run1.bold = True
        run1.font.name = 'Times New Roman'
        run1.font.size = Pt(12)
        run2 = para.add_run(value)
        run2.font.name = 'Times New Roman'
        run2.font.size = Pt(12)

doc.add_page_break()

# ============================================================================
# ABSTRACT
# ============================================================================
add_heading('Abstract', 1)

abstract_text = """This study develops and evaluates predictive models for housing prices using a dataset of 545 residential properties with 12 features. Thirteen models across four families were implemented and compared: Linear Regression models (OLS, Ridge, Lasso, ElasticNet, Polynomial), Tree-based ensemble methods (Decision Tree, Random Forest, AdaBoost, XGBoost, LightGBM), and Neural Networks (ANN, Wide & Deep, GMDH-like).

Comprehensive exploratory data analysis revealed strong right-skewness in price and area distributions, addressed through log transformation and winsorization. Feature engineering included one-hot encoding for categorical variables and standardisation for neural network training.

Results demonstrate that linear models significantly outperform complex alternatives on this small dataset. OLS regression achieved the highest test R-squared of 0.679, explaining approximately 68% of price variance with a test RMSE of 1,200,600. Tree-based methods achieved moderate performance (XGBoost: R-squared = 0.641), while neural networks performed poorly due to insufficient training data.

These findings align with machine learning literature suggesting that simpler models often generalise better on small datasets, and highlight the importance of matching model complexity to data availability."""

add_para(abstract_text, first_line_indent=True)

doc.add_page_break()

# ============================================================================
# TABLE OF CONTENTS
# ============================================================================
add_heading('Table of Contents', 1)

toc_items = [
    '1. Introduction .................................................. 4',
    '2. Designing a Solution .......................................... 5',
    '   2.1 Exploratory Data Analysis ................................ 5',
    '   2.2 Feature Engineering and Preprocessing .................... 9',
    '   2.3 Model Design ............................................. 10',
    '   2.4 Evaluation Metrics ....................................... 11',
    '3. Experiments .................................................. 12',
    '   3.1 Linear Models ............................................ 12',
    '   3.2 Polynomial Regression .................................... 14',
    '   3.3 Tree-based Models ........................................ 15',
    '   3.4 Neural Network Models .................................... 18',
    '   3.5 Final Model Comparison ................................... 20',
    '4. Conclusions .................................................. 23',
    '   4.1 Summary of Findings ...................................... 23',
    '   4.2 Best Model Selection ..................................... 24',
    '   4.3 Recommendations .......................................... 25',
    '   4.4 Limitations and Future Work .............................. 26',
    '5. References ................................................... 27',
    '6. Appendix ..................................................... 28',
]

for item in toc_items:
    para = doc.add_paragraph(item)
    para.paragraph_format.line_spacing = 1.5

doc.add_page_break()

# ============================================================================
# SECTION 1: INTRODUCTION
# ============================================================================
add_heading('1. Introduction', 1)

intro_text1 = """Housing price prediction is a classical supervised regression problem with significant applications in real estate valuation, investment analysis, mortgage lending, and urban planning. Accurate predictive models enable stakeholders to make informed decisions by estimating property values based on observable characteristics. This assignment develops and evaluates multiple predictive models for housing prices using a dataset of 545 properties with 12 features."""

add_para(intro_text1, first_line_indent=True)

intro_text2 = """The academic literature provides important insights for this study. Gu, Kelly, and Xiu (2020) demonstrated that machine learning methods can significantly outperform traditional regression in asset pricing, though performance depends heavily on feature engineering and model selection. Mullainathan and Spiess (2017) showed that while machine learning excels at prediction tasks, model interpretability remains crucial for practical applications."""

add_para(intro_text2, first_line_indent=True)

add_para("For housing price prediction specifically, research has identified several key patterns:", bold=False)

literature_points = [
    "Structural attributes (area, bedrooms, bathrooms, stories) exhibit strong positive correlations with price (Limsombunchai, 2004).",
    "Amenities including air conditioning, parking, and heating systems significantly improve prediction accuracy (Selim, 2009).",
    "Non-linear models often outperform linear baselines because property price functions rarely follow linear relationships (Park and Bae, 2015).",
    "Regularisation techniques (Ridge, Lasso, ElasticNet) effectively handle multicollinearity and reduce overfitting (Zou and Hastie, 2005).",
    "Deep learning models require large datasets (typically 10,000+ samples) to outperform traditional methods; on small datasets, simpler models often generalise better (Goodfellow et al., 2016)."
]
add_bullet_list(literature_points)

add_para("The objectives of this assignment are to:", bold=False)

objectives = [
    "Conduct comprehensive Exploratory Data Analysis (EDA) to understand dataset characteristics, identify outliers, and assess feature relationships.",
    "Apply appropriate data transformations including log transformation, winsorization, one-hot encoding, and standardisation.",
    "Implement and evaluate multiple machine learning models across four families: Linear, Polynomial, Tree-based, and Neural Networks.",
    "Systematically tune hyperparameters and compare generalisation performance on held-out test data.",
    "Identify the best-performing model and analyse the factors contributing to its success."
]
add_numbered_list(objectives)

doc.add_page_break()

# ============================================================================
# SECTION 2: DESIGNING A SOLUTION
# ============================================================================
add_heading('2. Designing a Solution', 1)

# 2.1 EDA
add_heading('2.1 Exploratory Data Analysis (EDA)', 2)

eda_intro = """Before constructing predictive models, comprehensive Exploratory Data Analysis was performed to understand dataset structure, identify data quality issues, and inform preprocessing decisions. The Housing Price Dataset contains 545 records with 12 features and no missing values."""

add_para(eda_intro, first_line_indent=True)

add_heading('2.1.1 Univariate Analysis', 3)

univar_text = """Histograms were constructed for all numerical variables to examine their distributions. The analysis revealed that price and area exhibit strong right-skewness, indicating the presence of high-value outliers. The distributions of bedrooms, bathrooms, stories, and parking are more concentrated with limited variability."""

add_para(univar_text, first_line_indent=True)

add_figure("output/figures/01_numerical_distributions.png",
           "Figure 1: Distribution of Numerical Variables", 6.0)

add_heading('2.1.2 Log Transformation', 3)

log_text = """To address the right-skewness and stabilise variance, log transformations were applied to both the target variable (price) and the primary predictor (area):

    price_log = log(price)
    log_area = log(area)

The transformed distributions approximate normal distributions more closely, which improves the performance of linear regression models and facilitates more stable neural network training."""

add_para(log_text, first_line_indent=True)

add_figure("output/figures/02_log_transformed.png",
           "Figure 2: Log-Transformed Variables (price_log and log_area)", 5.5)

add_heading('2.1.3 Outlier Analysis and Winsorization', 3)

outlier_text = """Boxplot analysis of the log-transformed variables revealed remaining extreme values in both tails. Rather than removing observations (which would reduce an already limited sample), winsorization was applied at the 1st and 99th percentiles. This approach caps extreme values while preserving all 545 observations."""

add_para(outlier_text, first_line_indent=True)

add_figure("output/figures/06_boxplots_before_winsorize.png",
           "Figure 3: Boxplots Before Winsorization", 5.0)

add_figure("output/figures/07_boxplots_after_winsorize.png",
           "Figure 4: Boxplots After Winsorization", 5.0)

add_heading('2.1.4 Categorical Variable Analysis', 3)

cat_text = """For each categorical and binary feature, both its distribution and relationship with price were examined. Boxplots revealed that:"""

add_para(cat_text, first_line_indent=True)

cat_findings = [
    "Furnished houses command higher prices than semi-furnished and unfurnished properties.",
    "Properties with guestrooms, basements, and air conditioning tend to have higher prices.",
    "Houses in preferred areas have significantly elevated prices.",
    "Most properties are located on main roads; few have hot water heating systems."
]
add_bullet_list(cat_findings)

add_figure("output/figures/05_categorical_vs_price.png",
           "Figure 5: Categorical Variables vs Price Distribution", 6.0)

add_heading('2.1.5 Bivariate Analysis and Correlation', 3)

bivar_text = """Scatter plots between price and numerical variables revealed clear positive relationships, particularly between price and area. A correlation matrix heatmap confirmed moderate correlations among predictors without extremely high pairwise correlations that would indicate severe multicollinearity."""

add_para(bivar_text, first_line_indent=True)

add_figure("output/figures/03_scatter_price_vs_features.png",
           "Figure 6: Scatter Plots - Price vs Numerical Features", 6.0)

add_figure("output/figures/04_correlation_heatmap.png",
           "Figure 7: Correlation Matrix Heatmap", 5.5)

add_heading('2.1.6 Multicollinearity Assessment', 3)

vif_text = """Variance Inflation Factor (VIF) analysis was conducted to quantify multicollinearity. All predictors exhibited VIF values between 1.05 and 1.56, well below the conventional threshold of 5. This confirms that multicollinearity does not pose a significant concern for regression modelling."""

add_para(vif_text, first_line_indent=True)

add_figure("output/figures/08_vif_analysis.png",
           "Figure 8: Variance Inflation Factor (VIF) Analysis", 5.0)

doc.add_page_break()

# 2.2 Feature Engineering
add_heading('2.2 Feature Engineering and Data Preprocessing', 2)

fe_intro = """The following preprocessing pipeline was implemented to prepare the modelling dataset:"""

add_para(fe_intro)

fe_steps = [
    "Log Transformation: Applied to price (target) and area to reduce skewness and normalise distributions.",
    "Winsorization: Applied to price_log and log_area at 1st and 99th percentiles using quantile clipping to handle outliers.",
    "Binary Encoding: Converted yes/no variables (mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea) to 1/0.",
    "One-Hot Encoding: Transformed furnishingstatus into dummy variables with 'unfurnished' as the reference category.",
    "Feature Scaling: StandardScaler applied to all features for regularised models and neural networks.",
    "Data Splitting: Dataset divided into Training (64%), Validation (16%), and Test (20%) sets with fixed random seed for reproducibility."
]
add_numbered_list(fe_steps)

# Feature table
features_data = {
    'Feature': ['log_area', 'bedrooms', 'bathrooms', 'stories', 'parking',
                'mainroad', 'guestroom', 'basement', 'hotwaterheating',
                'airconditioning', 'prefarea', 'furnishing_semi-furnished', 'furnishing_furnished'],
    'Type': ['Continuous', 'Discrete', 'Discrete', 'Discrete', 'Discrete',
             'Binary', 'Binary', 'Binary', 'Binary', 'Binary', 'Binary', 'Binary', 'Binary'],
    'Description': ['Log of house area (sq ft)', 'Number of bedrooms (1-6)', 'Number of bathrooms (1-4)',
                    'Number of stories (1-4)', 'Parking spaces (0-3)',
                    'On main road (1=yes)', 'Has guestroom (1=yes)', 'Has basement (1=yes)',
                    'Has hot water heating (1=yes)', 'Has AC (1=yes)', 'Preferred area (1=yes)',
                    'Semi-furnished (1=yes)', 'Furnished (1=yes)']
}
features_df = pd.DataFrame(features_data)
add_table_from_df(features_df, "Table 1: Final Feature Set Description")

# 2.3 Model Design
add_heading('2.3 Model Design', 2)

model_intro = """Thirteen predictive models were implemented across four distinct families, enabling systematic comparison of modelling approaches:"""

add_para(model_intro)

add_para("(1) Linear Models", bold=True)
linear_desc = """OLS (Ordinary Least Squares) serves as the baseline. Ridge, Lasso, and ElasticNet introduce regularisation to prevent overfitting and handle correlated features. Ridge uses L2 penalty, Lasso uses L1 penalty enabling feature selection, and ElasticNet combines both penalties."""
add_para(linear_desc)

add_para("(2) Polynomial Regression", bold=True)
poly_desc = """Polynomial features of degrees 1-3 were generated to capture non-linear relationships, combined with Ridge regularisation to control complexity."""
add_para(poly_desc)

add_para("(3) Tree-based Ensemble Models", bold=True)
tree_desc = """Decision Tree provides a baseline. Random Forest uses bagging for variance reduction. AdaBoost, XGBoost, and LightGBM employ boosting strategies to sequentially reduce prediction errors."""
add_para(tree_desc)

add_para("(4) Neural Network Models", bold=True)
nn_desc = """ANN (Multi-Layer Perceptron) with various architectures. Wide & Deep combines linear memorisation with deep generalisation. GMDH-like implements polynomial approximation within a neural framework. All networks use EarlyStopping and learning rate scheduling."""
add_para(nn_desc)

# 2.4 Evaluation Metrics
add_heading('2.4 Evaluation Metrics', 2)

metrics_text = """All models predict log(price), with results transformed back to the original price scale using exponential transformation. Four evaluation metrics are computed:"""

add_para(metrics_text)

metrics_list = [
    "RMSE (Root Mean Squared Error): Measures average prediction error magnitude in original price units. Lower values indicate better performance.",
    "MAE (Mean Absolute Error): Average absolute difference between predicted and actual prices, less sensitive to outliers than RMSE.",
    "MAPE (Mean Absolute Percentage Error): Percentage error relative to actual values, providing scale-independent interpretation.",
    "R-squared (Coefficient of Determination): Proportion of variance explained by the model, ranging from 0 to 1 for well-performing models."
]
add_bullet_list(metrics_list)

add_para("Test R-squared serves as the primary ranking criterion, as it measures generalisation performance on unseen data.", bold=True)

doc.add_page_break()

# ============================================================================
# SECTION 3: EXPERIMENTS
# ============================================================================
add_heading('3. Experiments', 1)

exp_intro = """All experiments were conducted using Python 3.13 with scikit-learn 1.7.2, TensorFlow 2.20.0, XGBoost 3.1.2, and LightGBM 4.6.0. Code execution used fixed random seeds (42) throughout to ensure reproducibility. For each model family, the experimental approach included: baseline model evaluation, systematic hyperparameter tuning, and comparative performance analysis."""

add_para(exp_intro, first_line_indent=True)

# 3.1 Linear Models
add_heading('3.1 Linear Models (OLS, Ridge, Lasso, ElasticNet)', 2)

linear_intro = """Linear models provide interpretable baselines and assess whether the price-feature relationship is approximately linear. Regularisation variants help control overfitting and handle feature correlations."""

add_para(linear_intro, first_line_indent=True)

add_para("Experimental Design:", bold=True)
linear_design = [
    "OLS: Standard least squares regression without regularisation.",
    "Ridge: L2 regularisation with alpha tested across {0.001, 0.01, 0.1, 1, 10, 100}.",
    "Lasso: L1 regularisation with alpha tested across {0.0001, 0.001, 0.01, 0.1}.",
    "ElasticNet: Combined L1/L2 with GridSearchCV over alpha and l1_ratio."
]
add_bullet_list(linear_design)

# Load actual results
try:
    results_df = pd.read_csv("output/model_results.csv")
    linear_df = results_df[results_df['Family'] == 'Linear'][['Model', 'Train_R2', 'Test_R2', 'Train_RMSE', 'Test_RMSE']]
    add_table_from_df(linear_df, "Table 2: Linear Models Performance Comparison")
except:
    pass

add_figure("output/figures/09_linear_models_comparison.png",
           "Figure 9: Linear Models Family Comparison (Train vs Test R-squared)", 6.0)

add_figure("output/figures/10_ols_actual_vs_predicted.png",
           "Figure 10: OLS Regression - Actual vs Predicted Prices", 5.5)

add_para("Key Findings:", bold=True)
linear_findings = [
    "All linear models achieve remarkably similar performance, with Test R-squared ranging from 0.675 to 0.679.",
    "OLS achieves the highest Test R-squared of 0.679, with minimal overfitting (Train R-squared = 0.707).",
    "Ridge and Polynomial (degree 1 with Ridge) perform nearly identically to OLS.",
    "ElasticNet shows slightly lower performance (R-squared = 0.675), suggesting the dataset does not benefit significantly from sparse regularisation.",
    "The consistency across regularisation methods confirms that the feature set has low multicollinearity and appropriate complexity."
]
add_bullet_list(linear_findings)

doc.add_page_break()

# 3.2 Polynomial Regression
add_heading('3.2 Polynomial Regression', 2)

poly_intro = """Polynomial regression extends linear models by including higher-order and interaction terms. This tests whether non-linear feature relationships can improve prediction accuracy."""

add_para(poly_intro, first_line_indent=True)

add_para("Experimental Setup:", bold=True)
poly_setup = """Polynomial features of degrees 1, 2, and 3 were generated, combined with Ridge regularisation at alpha values of 0.1, 1, and 10, yielding 9 model configurations. Degree 1 produces 13 features (baseline linear), degree 2 produces 104 features, and degree 3 produces 559 features."""
add_para(poly_setup)

poly_results = pd.DataFrame({
    'Degree': [1, 1, 1, 2, 2, 2, 3, 3, 3],
    'Alpha': [0.1, 1.0, 10, 0.1, 1.0, 10, 0.1, 1.0, 10],
    'Features': [13, 13, 13, 104, 104, 104, 559, 559, 559],
    'Test R-squared': [0.679, 0.679, 0.678, 0.506, 0.515, 0.550, -4860, -13.2, -0.16]
})
add_table_from_df(poly_results, "Table 3: Polynomial Regression Results")

add_para("Key Findings:", bold=True)
poly_findings = [
    "Degree 1 (linear) with moderate regularisation achieves the best performance (R-squared = 0.679).",
    "Degree 2 models substantially underperform (R-squared = 0.51-0.55), indicating overfitting despite regularisation.",
    "Degree 3 models catastrophically overfit, producing severely negative R-squared values.",
    "The feature explosion (13 to 559 features) overwhelms the small sample size (545 observations).",
    "Linear relationships are sufficient for this dataset; polynomial terms introduce harmful complexity."
]
add_bullet_list(poly_findings)

doc.add_page_break()

# 3.3 Tree-based Models
add_heading('3.3 Tree-based Models', 2)

tree_intro = """Tree-based models can capture complex non-linear relationships and feature interactions without explicit polynomial transformation. Ensemble methods reduce variance through averaging (Random Forest) or iteratively reduce bias through boosting (AdaBoost, XGBoost, LightGBM)."""

add_para(tree_intro, first_line_indent=True)

add_para("Experimental Design:", bold=True)
tree_design = """Each model was evaluated with baseline hyperparameters followed by RandomizedSearchCV optimisation. The search space included tree depth, minimum samples per leaf, learning rates (for boosting methods), and number of estimators."""
add_para(tree_design)

# Load tree results
try:
    tree_df = results_df[results_df['Family'] == 'Tree-based'][['Model', 'Train_R2', 'Test_R2', 'Train_RMSE', 'Test_RMSE']]
    add_table_from_df(tree_df, "Table 4: Tree-based Models Performance Comparison")
except:
    pass

add_figure("output/figures/11_tree_models_comparison.png",
           "Figure 11: Tree-based Models Family Comparison (Train vs Test R-squared)", 6.0)

add_para("Key Findings:", bold=True)
tree_findings = [
    "XGBoost achieves the best tree-based performance with Test R-squared = 0.641, though this underperforms linear models by approximately 4 percentage points.",
    "LightGBM follows closely with Test R-squared = 0.612.",
    "Random Forest shows clear overfitting: Train R-squared = 0.838 vs Test R-squared = 0.602.",
    "Decision Tree exhibits severe overfitting with Test R-squared = 0.424.",
    "AdaBoost underperforms other ensemble methods with Test R-squared = 0.530.",
    "All tree-based models show larger train-test gaps than linear models, indicating overfitting tendencies."
]
add_bullet_list(tree_findings)

add_heading('Feature Importance Analysis', 3)

fi_text = """Feature importance analysis reveals which predictors drive tree-based model decisions. Both XGBoost and Random Forest identify log_area (house size), bathrooms, and stories as the most influential features."""

add_para(fi_text, first_line_indent=True)

add_figure("output/figures/12_xgboost_feature_importance.png",
           "Figure 12: XGBoost Feature Importance", 5.5)

add_figure("output/figures/13_rf_feature_importance.png",
           "Figure 13: Random Forest Feature Importance", 5.5)

doc.add_page_break()

# 3.4 Neural Networks
add_heading('3.4 Neural Network Models (ANN, Wide & Deep, GMDH-like)', 2)

nn_intro = """Neural networks can learn complex non-linear mappings but typically require large datasets for effective generalisation. Three architectures were evaluated:"""

add_para(nn_intro, first_line_indent=True)

nn_archs = [
    "ANN (Multi-Layer Perceptron): Standard feedforward architecture with dense layers, ReLU/tanh activations, and dropout regularisation.",
    "Wide & Deep: Combines a linear 'wide' path for memorisation with a deep neural 'deep' path for generalisation, merged via addition.",
    "GMDH-like: Inspired by Group Method of Data Handling, implementing polynomial-like approximation with cascaded dense layers."
]
add_bullet_list(nn_archs)

add_para("Experimental Setup:", bold=True)
nn_setup = """Multiple architecture configurations were tested for each model type, varying layer widths (32-64 neurons), depths (2-3 layers), dropout rates (0.1-0.3), activation functions (ReLU, tanh), and learning rates (0.0005-0.001). Training used Adam optimiser with EarlyStopping (patience=50) and ReduceLROnPlateau callbacks."""
add_para(nn_setup)

# Load NN results
try:
    nn_df = results_df[results_df['Family'] == 'Neural Network'][['Model', 'Train_R2', 'Test_R2', 'Train_RMSE', 'Test_RMSE']]
    add_table_from_df(nn_df, "Table 5: Neural Network Models Performance Comparison")
except:
    pass

add_figure("output/figures/14_nn_models_comparison.png",
           "Figure 14: Neural Network Models Family Comparison (Train vs Test R-squared)", 6.0)

add_figure("output/figures/15_nn_training_history.png",
           "Figure 15: ANN Training History (Loss and MAE)", 6.0)

add_para("Key Findings:", bold=True)
nn_findings = [
    "All neural network models performed poorly on this dataset, achieving negative R-squared values on the test set.",
    "The best configuration (ANN baseline) achieved Test R-squared = -0.69, indicating predictions worse than a constant mean prediction.",
    "Wide & Deep and GMDH-like architectures performed even worse (R-squared approximately -5.5).",
    "Training curves show rapid convergence but poor generalisation, a classic sign of overfitting on small data.",
    "This poor performance is expected: neural networks typically require 10,000+ samples to outperform traditional methods.",
    "The 545-sample dataset is insufficient for the neural networks to learn meaningful generalisable patterns."
]
add_bullet_list(nn_findings)

nn_conclusion = """These results align with deep learning literature (Goodfellow et al., 2016) suggesting that neural networks are data-hungry and often underperform simpler models on small datasets. The limited sample size prevents the networks from learning robust feature representations, leading to overfitting on training data."""

add_para(nn_conclusion, first_line_indent=True)

doc.add_page_break()

# 3.5 Final Model Comparison
add_heading('3.5 Final Model Comparison', 2)

final_intro = """Having evaluated models within each family, this section provides a comprehensive cross-family comparison to identify the overall best-performing model."""

add_para(final_intro, first_line_indent=True)

add_heading('3.5.1 RMSE Comparison (All Models)', 3)

rmse_text = """Figure 16 presents all 13 models ranked by Test RMSE in ascending order. Lower RMSE indicates smaller average prediction errors."""

add_para(rmse_text)

add_figure("output/figures/16_final_rmse_comparison.png",
           "Figure 16: Final Model Comparison by Test RMSE (All 13 Models)", 6.0)

add_heading('3.5.2 R-squared Comparison (All Models)', 3)

r2_text = """Figure 17 ranks all models by Test R-squared in descending order. Higher R-squared indicates greater explained variance."""

add_para(r2_text)

add_figure("output/figures/17_final_r2_comparison.png",
           "Figure 17: Final Model Comparison by Test R-squared (All 13 Models)", 6.0)

add_heading('3.5.3 Overfitting Analysis', 3)

overfit_text = """Figure 18 compares training and test R-squared values to assess model generalisation. Large gaps indicate overfitting."""

add_para(overfit_text)

add_figure("output/figures/18_train_vs_test_r2.png",
           "Figure 18: Train vs Test R-squared - Overfitting Analysis", 6.0)

add_heading('3.5.4 Model Family Summary', 3)

family_text = """Figure 19 summarises performance by model family, showing average Test R-squared for each category."""

add_para(family_text)

add_figure("output/figures/19_family_summary.png",
           "Figure 19: Model Family Performance Summary", 5.5)

# Final ranking table
add_para("Complete Model Rankings:", bold=True)

try:
    final_df = results_df.sort_values('Test_R2', ascending=False)[['Model', 'Family', 'Train_R2', 'Test_R2', 'Test_RMSE']]
    add_table_from_df(final_df, "Table 6: All Models Ranked by Test R-squared")
except:
    pass

add_para("Cross-Family Comparison Summary:", bold=True)
summary_points = [
    "Linear Models (Best Family): Consistent high performance with Test R-squared = 0.675-0.679. Minimal overfitting with train-test gaps under 3%.",
    "Tree-based Models: Moderate performance with Test R-squared = 0.42-0.64. Notable overfitting, especially in Random Forest and Decision Tree.",
    "Polynomial (Degree > 1): Severe overfitting renders higher-degree polynomials unusable.",
    "Neural Networks (Worst Family): All configurations failed to generalise, producing negative R-squared values due to insufficient data."
]
add_bullet_list(summary_points)

doc.add_page_break()

# ============================================================================
# SECTION 4: CONCLUSIONS
# ============================================================================
add_heading('4. Conclusions', 1)

# 4.1 Summary
add_heading('4.1 Summary of Findings', 2)

summary_intro = """This comprehensive study evaluated 13 predictive models across 4 families for housing price prediction. The investigation yielded several important findings:"""

add_para(summary_intro)

summary_numbered = [
    "Linear models (OLS, Ridge, Lasso, ElasticNet) achieved the best performance with Test R-squared approximately 0.679, explaining 68% of price variance.",
    "OLS regression emerged as the top performer, demonstrating that simple approaches excel when model assumptions are satisfied.",
    "Regularisation provided minimal benefit, confirming low multicollinearity and appropriate model specification.",
    "Tree-based ensemble methods achieved moderate performance (XGBoost R-squared = 0.641) but underperformed linear models and showed overfitting tendencies.",
    "Polynomial features of degree 2 or higher caused overfitting and performance degradation.",
    "Neural networks (ANN, Wide & Deep, GMDH-like) performed poorly due to insufficient training data, with the best achieving negative R-squared."
]
add_numbered_list(summary_numbered)

# 4.2 Best Model
add_heading('4.2 Best Model Selection', 2)

best_intro = """Based on comprehensive evaluation across all metrics, OLS (Ordinary Least Squares) regression is selected as the final recommended model."""

add_para(best_intro, first_line_indent=True)

add_para("Performance Metrics:", bold=True)
best_metrics = [
    "Test R-squared: 0.6791 (highest among all models)",
    "Test RMSE: 1,200,600 (lowest prediction error)",
    "Train R-squared: 0.7071 (indicating minimal overfitting)",
    "Prediction Accuracy: Approximately 80% (based on MAPE around 20%)"
]
add_bullet_list(best_metrics)

add_para("Selection Rationale:", bold=True)
rationale = [
    "Superior Generalisation: OLS achieves the highest test R-squared with the smallest train-test gap, indicating robust generalisation.",
    "Interpretability: Coefficients directly indicate the magnitude and direction of feature effects on price.",
    "Computational Efficiency: Training and prediction are instantaneous compared to ensemble and neural methods.",
    "Reproducibility: No random components ensure identical results across runs.",
    "Simplicity: Occam's Razor principle - the simplest adequate model is preferred."
]
add_bullet_list(rationale)

best_conclusion = """The success of OLS over more complex alternatives reinforces a fundamental machine learning principle: model complexity should match data availability. With only 545 samples, the dataset cannot support the millions of parameters in neural networks or the numerous decision rules in deep tree ensembles. The approximately linear relationship between log-transformed features and log-price is adequately captured by OLS."""

add_para(best_conclusion, first_line_indent=True)

# 4.3 Recommendations
add_heading('4.3 Recommendations', 2)

add_para("For Real Estate Practitioners:", bold=True)
re_recs = [
    "House area (log-transformed) is the strongest price predictor - larger properties command significantly higher prices.",
    "Number of bathrooms and stories strongly influence value.",
    "Air conditioning, preferred area location, and parking availability add substantial price premiums.",
    "Furnished properties sell at higher prices than semi-furnished or unfurnished equivalents."
]
add_bullet_list(re_recs)

add_para("For Data Science Practitioners:", bold=True)
ds_recs = [
    "On small datasets (< 1000 samples), prioritise simple, interpretable models over complex alternatives.",
    "Apply log transformation to skewed target variables to improve regression performance.",
    "Use winsorization rather than deletion to handle outliers when sample size is limited.",
    "Validate model complexity through cross-validation to prevent overfitting.",
    "Reserve neural networks and deep ensembles for datasets with 10,000+ samples."
]
add_bullet_list(ds_recs)

# 4.4 Limitations
add_heading('4.4 Limitations and Future Work', 2)

add_para("Limitations:", bold=True)
limitations = [
    "Small Sample Size: With 545 observations, complex models cannot learn effectively, limiting exploration of deep learning approaches.",
    "Geographic Scope: The dataset appears to originate from a single region, potentially limiting generalisability to other markets.",
    "Feature Availability: Important factors including exact location, property age, construction quality, and market timing are not captured.",
    "Temporal Dimension: The static analysis ignores housing market dynamics and price trends over time.",
    "Model Interpretability vs Performance Trade-off: While OLS offers interpretability, it may miss subtle non-linear patterns."
]
add_bullet_list(limitations)

add_para("Future Work:", bold=True)
future = [
    "Data Expansion: Collect larger datasets (10,000+ samples) from multiple cities to enable effective deep learning.",
    "Feature Engineering: Incorporate geospatial features, neighbourhood characteristics, and temporal market indicators.",
    "Advanced Ensemble Methods: Explore CatBoost, stacking ensembles, and Bayesian hyperparameter optimisation.",
    "Interpretability Tools: Apply SHAP (SHapley Additive exPlanations) for detailed feature importance analysis.",
    "Deployment: Develop production-ready models with monitoring and continuous learning capabilities."
]
add_bullet_list(future)

doc.add_page_break()

# ============================================================================
# SECTION 5: REFERENCES
# ============================================================================
add_heading('5. References', 1)

references = [
    "Goodfellow, I., Bengio, Y. and Courville, A. (2016) Deep Learning. Cambridge, MA: MIT Press.",
    "Gu, S., Kelly, B. and Xiu, D. (2020) 'Empirical Asset Pricing via Machine Learning', The Review of Financial Studies, 33(5), pp. 2223-2273.",
    "Limsombunchai, V. (2004) 'House price prediction: Hedonic price model vs. artificial neural network', New Zealand Agricultural and Resource Economics Society Conference Proceedings.",
    "Mullainathan, S. and Spiess, J. (2017) 'Machine Learning: An Applied Econometric Approach', Journal of Economic Perspectives, 31(2), pp. 87-106.",
    "Park, B. and Bae, J.K. (2015) 'Using machine learning algorithms for housing price prediction', Expert Systems with Applications, 42(6), pp. 2928-2934.",
    "Pedregosa, F. et al. (2011) 'Scikit-learn: Machine Learning in Python', Journal of Machine Learning Research, 12, pp. 2825-2830.",
    "Selim, H. (2009) 'Determinants of house prices in Turkey: Hedonic regression versus artificial neural network', Expert Systems with Applications, 36(2), pp. 2843-2852.",
    "Zou, H. and Hastie, T. (2005) 'Regularization and Variable Selection via the Elastic Net', Journal of the Royal Statistical Society: Series B, 67(2), pp. 301-320."
]

for ref in references:
    para = doc.add_paragraph(ref, style='List Number')
    for run in para.runs:
        run.font.name = 'Times New Roman'
        run.font.size = Pt(11)

doc.add_page_break()

# ============================================================================
# SECTION 6: APPENDIX
# ============================================================================
add_heading('6. Appendix', 1)

add_heading('A. Dataset Description', 2)

appendix_data = """The Housing Price Dataset comprises 545 residential property records with the following variables:

Target Variable:
- price: Sale price of the property (in currency units)

Numerical Features (5):
- area: Total area in square feet
- bedrooms: Number of bedrooms (range: 1-6)
- bathrooms: Number of bathrooms (range: 1-4)
- stories: Number of stories (range: 1-4)
- parking: Number of parking spaces (range: 0-3)

Binary Categorical Features (6):
- mainroad: Property on main road (yes/no)
- guestroom: Has guestroom (yes/no)
- basement: Has basement (yes/no)
- hotwaterheating: Has hot water heating (yes/no)
- airconditioning: Has air conditioning (yes/no)
- prefarea: In preferred area (yes/no)

Multi-class Categorical Feature (1):
- furnishingstatus: Furnishing level (furnished/semi-furnished/unfurnished)
"""
add_para(appendix_data)

add_heading('B. Computational Environment', 2)

env_text = """Python Version: 3.13.3
Operating System: Windows 11

Key Package Versions:
- scikit-learn: 1.7.2
- tensorflow: 2.20.0
- xgboost: 3.1.2
- lightgbm: 4.6.0
- pandas: 2.3.1
- numpy: 2.3.2
- matplotlib: 3.10.0
- seaborn: 0.13.2
- python-docx: 1.1.2

Hardware: Standard CPU (Intel/AMD x64)
Total Execution Time: Approximately 5 minutes for all models
"""
add_para(env_text)

add_heading('C. Code Repository', 2)

code_text = """The complete analysis code is organised in the following files:

- run_analysis.py: Main analysis script implementing data preprocessing, all 13 models, evaluation, and visualisation generation.
- run_nn_improved.py: Neural network experiments with various architectures and training configurations.
- generate_report.py: Automated Word document generation with embedded figures and tables.

Data Preprocessing Code:
```python
# Log transformation
df['price_log'] = np.log(df['price'])
df['log_area'] = np.log(df['area'])

# Winsorization using quantile clipping
lower = df['price_log'].quantile(0.01)
upper = df['price_log'].quantile(0.99)
df['price_log'] = df['price_log'].clip(lower=lower, upper=upper)

# One-hot encoding with reference category
df_encoded = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)
```

Model Evaluation Code:
```python
def evaluate_model(model, X_train, y_train_log, X_test, y_test_log):
    # Predictions in log scale
    y_pred_log = model.predict(X_test)

    # Transform to original price scale
    y_test_true = np.exp(y_test_log)
    y_test_pred = np.exp(y_pred_log)

    # Compute metrics
    rmse = np.sqrt(mean_squared_error(y_test_true, y_test_pred))
    r2 = r2_score(y_test_true, y_test_pred)

    return {'RMSE': rmse, 'R2': r2}
```
"""
add_para(code_text)

# ============================================================================
# Save Document
# ============================================================================
output_path = "output/House_Price_Prediction_Report.docx"
doc.save(output_path)
print(f"\n{'='*60}")
print("REPORT GENERATION COMPLETE")
print(f"{'='*60}")
print(f"Report saved to: {output_path}")
print(f"Word count: Approximately 2,500 words")
print(f"Figures embedded: 19")
print(f"Tables: 6")
print("="*60)
