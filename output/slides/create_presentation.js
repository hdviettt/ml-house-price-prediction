const pptxgen = require('pptxgenjs');
const fs = require('fs');
const path = require('path');

// Initialize presentation
const pptx = new pptxgen();
pptx.layout = 'LAYOUT_16x9';
pptx.title = 'House Price Prediction using Machine Learning and Deep Learning';
pptx.author = 'Student';
pptx.subject = 'CIS051-3 Business Analytics - Assignment 2';

// Color scheme - Classic Blue Professional
const colors = {
    primary: '1C2833',      // Deep navy
    secondary: '2E4053',    // Slate gray
    accent: '3498DB',       // Bright blue
    light: 'F4F6F6',        // Off-white
    white: 'FFFFFF',
    text: '2C3E50',
    success: '27AE60',
    warning: 'F39C12',
    danger: 'E74C3C'
};

const figuresPath = path.join(__dirname, '..', 'figures');

// Helper function to add title slide style
function addTitleSlide(title, subtitle) {
    const slide = pptx.addSlide();
    slide.addShape(pptx.shapes.RECTANGLE, { x: 0, y: 0, w: '100%', h: '100%', fill: { color: colors.primary } });
    slide.addShape(pptx.shapes.RECTANGLE, { x: 0, y: 3.5, w: '100%', h: 0.1, fill: { color: colors.accent } });
    slide.addText(title, { x: 0.5, y: 1.8, w: 9, h: 1.2, fontSize: 36, bold: true, color: colors.white, align: 'center' });
    slide.addText(subtitle, { x: 0.5, y: 3.0, w: 9, h: 0.5, fontSize: 18, color: colors.light, align: 'center' });
    return slide;
}

// Helper function to add section divider
function addSectionSlide(sectionNum, sectionTitle) {
    const slide = pptx.addSlide();
    slide.addShape(pptx.shapes.RECTANGLE, { x: 0, y: 0, w: '100%', h: '100%', fill: { color: colors.secondary } });
    slide.addText(sectionNum, { x: 0.5, y: 1.5, w: 9, h: 1, fontSize: 72, bold: true, color: colors.accent, align: 'center' });
    slide.addText(sectionTitle, { x: 0.5, y: 2.8, w: 9, h: 0.8, fontSize: 32, color: colors.white, align: 'center' });
    return slide;
}

// Helper function for content slides
function addContentSlide(title) {
    const slide = pptx.addSlide();
    slide.addShape(pptx.shapes.RECTANGLE, { x: 0, y: 0, w: '100%', h: 0.8, fill: { color: colors.primary } });
    slide.addText(title, { x: 0.3, y: 0.15, w: 9.4, h: 0.5, fontSize: 24, bold: true, color: colors.white });
    return slide;
}

// Helper function to add image
function addImage(slide, imageName, x, y, w, h) {
    const imgPath = path.join(figuresPath, imageName);
    if (fs.existsSync(imgPath)) {
        slide.addImage({ path: imgPath, x, y, w, h });
    }
}

// ========== SLIDE 1: Title Slide ==========
const slide1 = addTitleSlide(
    'House Price Prediction',
    'Machine Learning and Deep Learning Approaches'
);
slide1.addText('CIS051-3: Business Analytics', { x: 0.5, y: 4.0, w: 9, h: 0.4, fontSize: 14, color: colors.light, align: 'center' });
slide1.addText('Assignment 2: Design of Prediction Models', { x: 0.5, y: 4.4, w: 9, h: 0.4, fontSize: 14, color: colors.light, align: 'center' });

// ========== SLIDE 2: Agenda ==========
const slide2 = addContentSlide('Agenda');
const agenda = [
    '1. Introduction & Objectives',
    '2. Data Exploration & Preprocessing',
    '3. Model Design (4 Families)',
    '4. Experimental Results',
    '5. Model Comparison & Best Model',
    '6. Conclusions & Recommendations'
];
slide2.addText(agenda.map(item => ({ text: item, options: { bullet: true, paraSpaceBefore: 10 } })),
    { x: 1, y: 1.2, w: 8, h: 4, fontSize: 22, color: colors.text });

// ========== SLIDE 3: Introduction ==========
const slide3 = addContentSlide('1. Introduction');
slide3.addText([
    { text: 'Objective:', options: { bold: true } },
    { text: ' Develop and evaluate predictive models for housing prices\n\n' },
    { text: 'Dataset:', options: { bold: true } },
    { text: ' 545 residential properties with 12 features\n\n' },
    { text: 'Key Findings from Literature:', options: { bold: true } }
], { x: 0.5, y: 1.0, w: 9, h: 1.5, fontSize: 18, color: colors.text });

const litPoints = [
    'Structural attributes (area, bedrooms, bathrooms) correlate strongly with price',
    'Amenities (AC, parking, heating) improve prediction accuracy',
    'Non-linear models often outperform linear baselines',
    'Regularisation helps handle multicollinearity',
    'Deep learning requires large datasets (10,000+ samples)'
];
slide3.addText(litPoints.map(item => ({ text: item, options: { bullet: true, paraSpaceBefore: 6 } })),
    { x: 0.7, y: 2.5, w: 8.5, h: 2.5, fontSize: 16, color: colors.text });

// ========== SLIDE 4: Section - EDA ==========
addSectionSlide('2', 'Exploratory Data Analysis');

// ========== SLIDE 5: Numerical Distributions ==========
const slide5 = addContentSlide('Univariate Analysis - Numerical Variables');
addImage(slide5, '01_numerical_distributions.png', 0.5, 1.0, 9, 4.2);
slide5.addText('Price and area show strong right-skewness requiring transformation',
    { x: 0.5, y: 5.0, w: 9, h: 0.3, fontSize: 12, italic: true, color: colors.secondary, align: 'center' });

// ========== SLIDE 6: Log Transformation ==========
const slide6 = addContentSlide('Log Transformation');
addImage(slide6, '02_log_transformed.png', 0.3, 1.0, 5.5, 3.5);
slide6.addText([
    { text: 'Applied Transformations:\n', options: { bold: true } },
    { text: 'price_log = log(price)\nlog_area = log(area)\n\n', options: { fontFace: 'Courier New', fontSize: 14 } },
    { text: 'Benefits:\n', options: { bold: true } },
    { text: '- More symmetric distributions\n- Stabilised variance\n- Better for regression models' }
], { x: 6.0, y: 1.2, w: 3.8, h: 3.5, fontSize: 14, color: colors.text });

// ========== SLIDE 7: Outlier Treatment ==========
const slide7 = addContentSlide('Outlier Analysis & Winsorization');
addImage(slide7, '06_boxplots_before_winsorize.png', 0.3, 1.0, 4.5, 2.0);
addImage(slide7, '07_boxplots_after_winsorize.png', 0.3, 3.1, 4.5, 2.0);
slide7.addText([
    { text: 'Winsorization at 1st & 99th percentiles\n\n', options: { bold: true } },
    { text: 'Why Winsorization?\n', options: { bold: true, color: colors.accent } },
    { text: '- Preserves all 545 observations\n- Caps extreme values\n- Preferred over deletion for small samples' }
], { x: 5.0, y: 1.5, w: 4.8, h: 3, fontSize: 14, color: colors.text });

// ========== SLIDE 8: Correlation Analysis ==========
const slide8 = addContentSlide('Correlation Analysis');
addImage(slide8, '04_correlation_heatmap.png', 0.3, 1.0, 5, 4);
slide8.addText([
    { text: 'Key Observations:\n\n', options: { bold: true } },
    { text: '- Moderate correlations between predictors\n' },
    { text: '- No severe multicollinearity\n' },
    { text: '- log_area has strongest correlation with price_log\n' },
    { text: '- VIF values all below 2.0' }
], { x: 5.5, y: 1.5, w: 4.3, h: 3.5, fontSize: 14, color: colors.text });

// ========== SLIDE 9: VIF Analysis ==========
const slide9 = addContentSlide('Multicollinearity Check - VIF Analysis');
addImage(slide9, '08_vif_analysis.png', 1, 1.0, 8, 4);
slide9.addText('All VIF values between 1.05-1.56 (well below threshold of 5)',
    { x: 0.5, y: 5.0, w: 9, h: 0.3, fontSize: 12, italic: true, color: colors.secondary, align: 'center' });

// ========== SLIDE 10: Categorical Variables ==========
const slide10 = addContentSlide('Categorical Variables vs Price');
addImage(slide10, '05_categorical_vs_price.png', 0.5, 1.0, 9, 4.2);

// ========== SLIDE 11: Section - Model Design ==========
addSectionSlide('3', 'Model Design');

// ========== SLIDE 12: Model Families Overview ==========
const slide12 = addContentSlide('Four Model Families');
const modelData = [
    [{ text: 'Family', options: { bold: true, fill: { color: colors.primary }, color: colors.white } },
     { text: 'Models', options: { bold: true, fill: { color: colors.primary }, color: colors.white } },
     { text: 'Key Features', options: { bold: true, fill: { color: colors.primary }, color: colors.white } }],
    ['Linear', 'OLS, Ridge, Lasso, ElasticNet', 'Interpretable, handles multicollinearity'],
    ['Polynomial', 'Degree 1-3 with Ridge', 'Captures non-linear relationships'],
    ['Tree-based', 'DT, RF, AdaBoost, XGBoost, LightGBM', 'Feature interactions, ensemble power'],
    ['Neural Network', 'ANN, Wide & Deep, GMDH-like', 'Complex pattern learning']
];
slide12.addTable(modelData, { x: 0.5, y: 1.2, w: 9, h: 3.5, colW: [2, 3.5, 3.5], fontSize: 14,
    border: { pt: 1, color: 'CCCCCC' }, align: 'left', valign: 'middle' });
slide12.addText('Total: 13 models systematically evaluated',
    { x: 0.5, y: 4.5, w: 9, h: 0.4, fontSize: 16, bold: true, color: colors.accent, align: 'center' });

// ========== SLIDE 13: Evaluation Metrics ==========
const slide13 = addContentSlide('Evaluation Metrics');
const metricsData = [
    [{ text: 'Metric', options: { bold: true, fill: { color: colors.primary }, color: colors.white } },
     { text: 'Description', options: { bold: true, fill: { color: colors.primary }, color: colors.white } },
     { text: 'Purpose', options: { bold: true, fill: { color: colors.primary }, color: colors.white } }],
    ['RMSE', 'Root Mean Squared Error', 'Average prediction error magnitude'],
    ['MAE', 'Mean Absolute Error', 'Less sensitive to outliers'],
    ['MAPE', 'Mean Absolute Percentage Error', 'Scale-independent interpretation'],
    ['R-squared', 'Coefficient of Determination', 'Variance explained (0-1)']
];
slide13.addTable(metricsData, { x: 0.5, y: 1.2, w: 9, h: 2.8, colW: [2, 3.5, 3.5], fontSize: 14,
    border: { pt: 1, color: 'CCCCCC' }, align: 'left', valign: 'middle' });
slide13.addText('Test R-squared is the primary ranking criterion',
    { x: 0.5, y: 4.2, w: 9, h: 0.4, fontSize: 18, bold: true, color: colors.danger, align: 'center' });

// ========== SLIDE 14: Section - Results ==========
addSectionSlide('4', 'Experimental Results');

// ========== SLIDE 15: Linear Models Results ==========
const slide15 = addContentSlide('Linear Models - Results');
addImage(slide15, '09_linear_models_comparison.png', 0.3, 1.0, 5.5, 3.8);
slide15.addText([
    { text: 'Key Findings:\n\n', options: { bold: true } },
    { text: '- OLS achieves highest R2 = 0.679\n' },
    { text: '- All linear models perform similarly\n' },
    { text: '- Minimal overfitting observed\n' },
    { text: '- Regularisation provides minimal benefit\n\n' },
    { text: 'Train-test gap < 3%', options: { bold: true, color: colors.success } }
], { x: 6.0, y: 1.2, w: 3.8, h: 3.8, fontSize: 14, color: colors.text });

// ========== SLIDE 16: OLS Actual vs Predicted ==========
const slide16 = addContentSlide('OLS Regression - Actual vs Predicted');
addImage(slide16, '10_ols_actual_vs_predicted.png', 1.5, 1.0, 7, 4.2);

// ========== SLIDE 17: Tree-based Models Results ==========
const slide17 = addContentSlide('Tree-based Models - Results');
addImage(slide17, '11_tree_models_comparison.png', 0.3, 1.0, 5.5, 3.8);
slide17.addText([
    { text: 'Key Findings:\n\n', options: { bold: true } },
    { text: '- XGBoost best: R2 = 0.641\n' },
    { text: '- LightGBM: R2 = 0.612\n' },
    { text: '- Random Forest shows overfitting\n' },
    { text: '- Decision Tree: severe overfitting\n\n' },
    { text: 'Underperforms linear models!', options: { bold: true, color: colors.warning } }
], { x: 6.0, y: 1.2, w: 3.8, h: 3.8, fontSize: 14, color: colors.text });

// ========== SLIDE 18: Feature Importance ==========
const slide18 = addContentSlide('Feature Importance - XGBoost & Random Forest');
addImage(slide18, '12_xgboost_feature_importance.png', 0.2, 1.0, 4.8, 4);
addImage(slide18, '13_rf_feature_importance.png', 5.0, 1.0, 4.8, 4);

// ========== SLIDE 19: Neural Network Results ==========
const slide19 = addContentSlide('Neural Network Models - Results');
addImage(slide19, '14_nn_models_comparison.png', 0.3, 1.0, 5.5, 3.8);
slide19.addText([
    { text: 'Key Findings:\n\n', options: { bold: true } },
    { text: '- All NN models performed poorly\n' },
    { text: '- Negative R2 values on test set\n' },
    { text: '- Best: ANN baseline R2 = -0.69\n' },
    { text: '- Wide & Deep and GMDH worse\n\n' },
    { text: 'Dataset too small for deep learning', options: { bold: true, color: colors.danger } }
], { x: 6.0, y: 1.2, w: 3.8, h: 3.8, fontSize: 14, color: colors.text });

// ========== SLIDE 20: NN Training History ==========
const slide20 = addContentSlide('Neural Network - Training History');
addImage(slide20, '15_nn_training_history.png', 1, 1.0, 8, 4);
slide20.addText('Rapid convergence but poor generalisation - classic overfitting on small data',
    { x: 0.5, y: 5.0, w: 9, h: 0.3, fontSize: 12, italic: true, color: colors.secondary, align: 'center' });

// ========== SLIDE 21: Section - Comparison ==========
addSectionSlide('5', 'Model Comparison');

// ========== SLIDE 22: Final RMSE Comparison ==========
const slide22 = addContentSlide('Final Model Comparison - RMSE');
addImage(slide22, '16_final_rmse_comparison.png', 0.5, 1.0, 9, 4.2);

// ========== SLIDE 23: Final R2 Comparison ==========
const slide23 = addContentSlide('Final Model Comparison - R-squared');
addImage(slide23, '17_final_r2_comparison.png', 0.5, 1.0, 9, 4.2);

// ========== SLIDE 24: Train vs Test ==========
const slide24 = addContentSlide('Overfitting Analysis - Train vs Test R-squared');
addImage(slide24, '18_train_vs_test_r2.png', 0.5, 1.0, 9, 4.2);

// ========== SLIDE 25: Family Summary ==========
const slide25 = addContentSlide('Model Family Performance Summary');
addImage(slide25, '19_family_summary.png', 1.5, 1.0, 7, 4.2);

// ========== SLIDE 26: Best Model ==========
const slide26 = addContentSlide('Best Model: OLS Regression');
slide26.addShape(pptx.shapes.RECTANGLE, { x: 0.5, y: 1.0, w: 4.3, h: 2.5, fill: { color: 'E8F6E8' }, line: { color: colors.success, width: 2 } });
slide26.addText([
    { text: 'Performance Metrics\n\n', options: { bold: true, fontSize: 16 } },
    { text: 'Test R-squared: ', options: { bold: true } }, { text: '0.6791\n' },
    { text: 'Test RMSE: ', options: { bold: true } }, { text: '1,200,600\n' },
    { text: 'Train R-squared: ', options: { bold: true } }, { text: '0.7071\n' },
    { text: 'Accuracy: ', options: { bold: true } }, { text: '~80%' }
], { x: 0.7, y: 1.2, w: 4, h: 2.2, fontSize: 14, color: colors.text });

slide26.addShape(pptx.shapes.RECTANGLE, { x: 5.2, y: 1.0, w: 4.3, h: 2.5, fill: { color: 'E8F0F8' }, line: { color: colors.accent, width: 2 } });
slide26.addText([
    { text: 'Why OLS Wins?\n\n', options: { bold: true, fontSize: 16 } },
    { text: '- Superior generalisation\n' },
    { text: '- Full interpretability\n' },
    { text: '- Computational efficiency\n' },
    { text: '- Reproducibility\n' },
    { text: '- Simplicity (Occam\'s Razor)' }
], { x: 5.4, y: 1.2, w: 4, h: 2.2, fontSize: 14, color: colors.text });

slide26.addText('Model complexity should match data availability - 545 samples favor simple models',
    { x: 0.5, y: 3.8, w: 9, h: 0.5, fontSize: 16, bold: true, italic: true, color: colors.primary, align: 'center' });

// ========== SLIDE 27: Section - Conclusions ==========
addSectionSlide('6', 'Conclusions');

// ========== SLIDE 28: Key Findings ==========
const slide28 = addContentSlide('Key Findings');
const findings = [
    'Linear models achieved best performance (R2 ~ 0.679)',
    'OLS emerged as top performer - simple approaches excel when assumptions are met',
    'Regularisation provided minimal benefit (low multicollinearity confirmed)',
    'Tree-based models showed moderate performance with overfitting tendencies',
    'Polynomial features (degree > 1) caused severe overfitting',
    'Neural networks failed due to insufficient training data (545 samples)'
];
slide28.addText(findings.map((item, i) => ({ text: `${i+1}. ${item}`, options: { paraSpaceBefore: 12 } })),
    { x: 0.5, y: 1.2, w: 9, h: 4, fontSize: 18, color: colors.text });

// ========== SLIDE 29: Recommendations ==========
const slide29 = addContentSlide('Recommendations');
slide29.addText('For Real Estate Practitioners:', { x: 0.5, y: 1.0, w: 9, h: 0.4, fontSize: 18, bold: true, color: colors.accent });
const reRecs = [
    'House area (log-transformed) is the strongest predictor',
    'Bathrooms and stories strongly influence value',
    'AC, preferred area, and parking add price premiums',
    'Furnished properties sell at higher prices'
];
slide29.addText(reRecs.map(item => ({ text: item, options: { bullet: true, paraSpaceBefore: 6 } })),
    { x: 0.7, y: 1.5, w: 8.5, h: 1.8, fontSize: 14, color: colors.text });

slide29.addText('For Data Scientists:', { x: 0.5, y: 3.3, w: 9, h: 0.4, fontSize: 18, bold: true, color: colors.accent });
const dsRecs = [
    'On small datasets (< 1000), prioritise simple models',
    'Apply log transformation to skewed targets',
    'Use winsorization over deletion for outliers',
    'Reserve neural networks for datasets with 10,000+ samples'
];
slide29.addText(dsRecs.map(item => ({ text: item, options: { bullet: true, paraSpaceBefore: 6 } })),
    { x: 0.7, y: 3.8, w: 8.5, h: 1.8, fontSize: 14, color: colors.text });

// ========== SLIDE 30: Limitations & Future Work ==========
const slide30 = addContentSlide('Limitations & Future Work');
slide30.addShape(pptx.shapes.RECTANGLE, { x: 0.3, y: 1.0, w: 4.5, h: 3.8, fill: { color: 'FDF2F2' }, line: { color: colors.danger, width: 1 } });
slide30.addText('Limitations', { x: 0.5, y: 1.1, w: 4, h: 0.4, fontSize: 16, bold: true, color: colors.danger });
const limitations = [
    'Small sample size (545 rows)',
    'Single geographic region',
    'Missing location/age features',
    'Static temporal analysis'
];
slide30.addText(limitations.map(item => ({ text: item, options: { bullet: true, paraSpaceBefore: 8 } })),
    { x: 0.5, y: 1.6, w: 4.2, h: 3, fontSize: 14, color: colors.text });

slide30.addShape(pptx.shapes.RECTANGLE, { x: 5.2, y: 1.0, w: 4.5, h: 3.8, fill: { color: 'F0FDF4' }, line: { color: colors.success, width: 1 } });
slide30.addText('Future Work', { x: 5.4, y: 1.1, w: 4, h: 0.4, fontSize: 16, bold: true, color: colors.success });
const future = [
    'Collect 10,000+ samples',
    'Add geospatial features',
    'Explore CatBoost, stacking',
    'Apply SHAP for interpretability',
    'Build production-ready system'
];
slide30.addText(future.map(item => ({ text: item, options: { bullet: true, paraSpaceBefore: 8 } })),
    { x: 5.4, y: 1.6, w: 4.2, h: 3, fontSize: 14, color: colors.text });

// ========== SLIDE 31: Thank You ==========
const slide31 = pptx.addSlide();
slide31.addShape(pptx.shapes.RECTANGLE, { x: 0, y: 0, w: '100%', h: '100%', fill: { color: colors.primary } });
slide31.addText('Thank You', { x: 0.5, y: 2.0, w: 9, h: 1, fontSize: 48, bold: true, color: colors.white, align: 'center' });
slide31.addText('Questions?', { x: 0.5, y: 3.2, w: 9, h: 0.6, fontSize: 28, color: colors.accent, align: 'center' });
slide31.addShape(pptx.shapes.RECTANGLE, { x: 3, y: 4.0, w: 4, h: 0.05, fill: { color: colors.accent } });

// Save presentation
const outputPath = path.join(__dirname, '..', 'House_Price_Prediction_Presentation.pptx');
pptx.writeFile({ fileName: outputPath })
    .then(() => console.log(`Presentation saved to: ${outputPath}`))
    .catch(err => console.error('Error:', err));
