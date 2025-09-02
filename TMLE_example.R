# In this example We'll use the 'pima.te' dataset from MASS package, which contains data on Pima Indian women, to answer the following question:
# Research Question: Does obesity (BMI > 30) cause an increased risk of diabetes?

# Step 0: Setup and Data Preparation

# --- 1. Load Libraries ---
library(MASS)
library(dplyr)
library(SuperLearner)
library(xgboost) 

# --- 2. Load and Prepare Data ---
# Load the Pima.te dataset
data(Pima.te)

# Define our research question variables from the raw data
Pima_prepared <- Pima.te %>%
  mutate(
    # Y (Outcome): 1 if has diabetes ("Yes"), 0 otherwise ("No")
    Y = ifelse(type == "Yes", 1, 0),
    
    # A (Treatment): 1 if BMI is over 30 (obese), 0 otherwise
    A = ifelse(bmi > 30, 1, 0)
  )

# --- 3. Create Final Analysis Dataset ---
# W (Covariates): All other relevant variables
W <- Pima_prepared %>%
  select(npreg, glu, bp, skin, ped, age)

# ObsData: Our final data frame for the analysis
ObsData <- bind_cols(
  Y = Pima_prepared$Y,
  A = Pima_prepared$A,
  W
)

# View the final prepared data
head(ObsData)


# -------------------------------------------- #

# Step 1: Estimate the Initial Outcome Model (Q-model)

set.seed(777) # for reproducibility

# Define the predictors for the model (A and W)
X_vars <- ObsData %>% select(-Y)

# Train a SuperLearner model for the outcome
# family = "binomial" is used because our outcome Y is binary (0 or 1).
# This is a key fix to ensure predictions are on the probability scale [0, 1].
q_model <- SuperLearner(
  Y = ObsData$Y, 
  X = X_vars,
  family = "binomial",
  SL.library = c("SL.glm", "SL.glmnet", "SL.xgboost")
)


# --- Get Initial Predictions (Q0) ---
# The G-computation algorithm

# 1. Get initial predictions for everyone based on their actual observed data
# The predictions from a binomial SuperLearner are probabilities
ObsData$Q_A_W <- predict(q_model, newdata = X_vars)$pred

# 2. Predict outcome if EVERYONE was obese (A=1)
X_vars_A1 <- X_vars %>% mutate(A = 1)
ObsData$Q_1_W <- predict(q_model, newdata = X_vars_A1)$pred

# 3. Predict outcome if EVERYONE was NOT obese (A=0)
X_vars_A0 <- X_vars %>% mutate(A = 0)
ObsData$Q_0_W <- predict(q_model, newdata = X_vars_A0)$pred


# -------------------------------------------- #

# Step 2: Estimate the Propensity Score Model (g-model)

set.seed(777) # for reproducibility

# The predictors are just the covariates W
# The outcome for this model is the treatment A
g_model <- SuperLearner(
  Y = ObsData$A,
  X = W,
  family = "binomial",
  SL.library = c("SL.glm", "SL.glmnet", "SL.xgboost")
)

# Get the predicted probability of being obese (A=1) for each person
ObsData$g_1_W <- predict(g_model, newdata = W)$pred

# A technical but important fix: bound the g-model predictions slightly away
# from 0 and 1 to prevent division by zero in the clever covariate step.
ObsData$g_1_W <- pmin(pmax(ObsData$g_1_W, 0.001), 0.999)

# The probability of not being obese is just 1 minus the probability of being obese
ObsData$g_0_W <- 1 - ObsData$g_1_W


# -------------------------------------------- #
# Step 3: Calculate the "Clever Covariate"

# Calculate the two parts of the clever covariate
ObsData$H_A1_W <- ifelse(ObsData$A == 1, 1 / ObsData$g_1_W, 0)
ObsData$H_A0_W <- ifelse(ObsData$A == 0, -1 / ObsData$g_0_W, 0)


# -------------------------------------------- #
# Step 4: Fluctuate the Estimate (The Targeting Step)

# --- Part A: Find the fluctuation parameter, epsilon ---
# We fit a logistic regression model.
# The offset is the logit-transformed initial prediction.
# Note: The "rank-deficient" warning is common here and can be ignored.
fluctuation_model <- glm(
  Y ~ -1 + H_A1_W + H_A0_W,
  offset = qlogis(ObsData$Q_A_W),
  family = "binomial",
  data = ObsData
)

# The coefficient from this model is our 'epsilon'
epsilon <- coef(fluctuation_model)

# --- Part B: Use epsilon to update the counterfactual predictions ---
# We update the 'what-if' predictions from Step 1

# Update the prediction for the A=1 (obese) scenario
# The update term is epsilon * (the clever covariate for A=1)
ObsData$Q_1_W_star <- plogis(qlogis(ObsData$Q_1_W) + epsilon["H_A1_W"] * (1 / ObsData$g_1_W))

# Update the prediction for the A=0 (not obese) scenario
# The update term is epsilon * (the clever covariate for A=0)
ObsData$Q_0_W_star <- plogis(qlogis(ObsData$Q_0_W) + epsilon["H_A0_W"] * (-1 / ObsData$g_0_W))

# The individual causal effect for each person is the difference 
# between their updated "what-if" predictions.
individual_effects <- ObsData$Q_1_W_star - ObsData$Q_0_W_star

# The ATE is the average of these individual effects
ATE_tmle <- mean(individual_effects)

# Print the final result
print(paste("TMLE Estimate of ATE:", round(ATE_tmle, 4)))





