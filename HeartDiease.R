
# Load Required Libraries
library(ggplot2); library(dplyr); library(corrplot); library(fastDummies)
library(caret); library(pscl); library(car); library(ROCR); library(pROC)
library(PerformanceAnalytics)

# -----------------------------------------------------
# Load Dataset (adjust path if needed)
# -----------------------------------------------------
# heart <- read.csv("heart.csv")  # or use read_excel("heart.xlsx") if Excel
str(heart); summary(heart); nrow(heart); ncol(heart)

# -----------------------------------------------------
# Data Cleaning & Transformation
# -----------------------------------------------------
heart$Cholesterol[heart$Cholesterol == 0] <- median(heart$Cholesterol[heart$Cholesterol != 0])
heart$RestingBP[heart$RestingBP == 0] <- median(heart$RestingBP[heart$RestingBP != 0])

# Convert categorical variables to factors
heart$Sex <- as.factor(heart$Sex)
heart$ChestPainType <- as.factor(heart$ChestPainType)
heart$FastingBS <- as.factor(heart$FastingBS)
heart$RestingECG <- as.factor(heart$RestingECG)
heart$ExerciseAngina <- as.factor(heart$ExerciseAngina)
heart$ST_Slope <- as.factor(heart$ST_Slope)
heart$HeartDisease <- as.factor(heart$HeartDisease)

# Create dummy variables (keep target column)
heart_dummy <- fastDummies::dummy_cols(
  heart,
  remove_first_dummy = TRUE,
  remove_selected_columns = FALSE
)

# Remove duplicate dummy target if created
if ("HeartDisease_1" %in% names(heart_dummy)) {
  heart_dummy <- heart_dummy %>% select(-HeartDisease_1)
}

# -----------------------------------------------------
# Exploratory Data Analysis
# -----------------------------------------------------
ggplot(heart, aes(x = HeartDisease, fill = Sex)) +
  geom_bar(position = "dodge") +
  labs(title = "Heart Disease by Sex")

ggplot(heart, aes(x = Cholesterol)) +
  geom_histogram(binwidth = 10, fill = "steelblue", color = "black") +
  labs(title = "Cholesterol Distribution")

# Correlation Plot
num_vars <- heart_dummy %>% select_if(is.numeric)
corrplot(cor(num_vars), method = "color", tl.cex = 0.8)

# -----------------------------------------------------
# Split Dataset (80/20)
# -----------------------------------------------------
set.seed(123)
split <- createDataPartition(heart_dummy$HeartDisease, p = 0.8, list = FALSE)
train <- heart_dummy[split, ]
test  <- heart_dummy[-split, ]

# -----------------------------------------------------
# Convert the dependent variable to numeric (0/1) if needed
train$HeartDisease <- as.numeric(as.character(train$HeartDisease))

# Create interaction terms
train$Age_log <- train$Age * log(train$Age)
train$MaxHR_log <- train$MaxHR * log(train$MaxHR)

# Fit the logistic regression model including interaction terms
logit_test <- glm(HeartDisease ~ Age + Age_log + MaxHR + MaxHR_log,
                  data = train, family = binomial)

# View summary
summary(logit_test)
ggplot(heart, aes(x = Age, y = MaxHR, color = HeartDisease)) +
  geom_point(alpha = 0.7, size = 2) +
  geom_smooth(method = "lm", se = FALSE, linetype = "dashed") +
  labs(
    title = "Age vs MaxHR Colored by Heart Disease",
    x = "Age",
    y = "Maximum Heart Rate"
  ) +
  theme_minimal()

# 2. Cholesterol Distribution by Heart Disease
ggplot(heart, aes(x = HeartDisease, y = Cholesterol, fill = HeartDisease)) +
  geom_boxplot(alpha = 0.8) +
  labs(
    title = "Cholesterol Levels by Heart Disease",
    x = "Heart Disease (0 = No, 1 = Yes)",
    y = "Cholesterol (mg/dl)"
  ) +
  theme_minimal()
# -----------------------------------------------------
# Model Evaluation
# -----------------------------------------------------
pred_prob <- predict(logreg2, newdata = test, type = "response")
pred_class <- as.factor(ifelse(pred_prob > 0.5, 1, 0))

# Confusion Matrix & Accuracy
conf_matrix <- confusionMatrix(pred_class, test$HeartDisease)
print(conf_matrix)
cat("Misclassification Error:", mean(pred_class != test$HeartDisease), "\n")

# ROC Curve & AUC
roc_obj <- roc(as.numeric(test$HeartDisease), as.numeric(pred_prob))
plot(roc_obj, col = "blue", main = "ROC Curve")
auc_val <- auc(roc_obj)
cat("AUC:", auc_val, "\n")

# -----------------------------------------------------
# Assumption Checks
# -----------------------------------------------------
if (length(coef(logreg2)) > 2) {
  print(vif(logreg2))
} else {
  cat("VIF not applicable — model has only one predictor.\n")
}

influencePlot(logreg2)
boxTidwell(HeartDisease ~ Age + MaxHR, ~1, data = train)

# -----------------------------------------------------
# Model Interpretation
# -----------------------------------------------------
odds_ratios <- exp(coef(logreg2))
conf_int <- exp(confint(logreg2))
odds_table <- cbind(
  OddsRatio = odds_ratios,
  CI_Lower = conf_int[, 1],
  CI_Upper = conf_int[, 2]
)
print(round(odds_table, 3))

# -----------------------------------------------------
# Summary Output
# -----------------------------------------------------
cat("\n Model Accuracy:", conf_matrix$overall['Accuracy'], "\n")
cat("AUC:", auc_val, "\n")
cat("Misclassification Error:", mean(pred_class != test$HeartDisease), "\n")