import pandas as pd
import math
from collections import defaultdict
import numpy as np
from sklearn.metrics import jaccard_score
from pydantic import BaseModel
from typing import Literal, Optional
import json
from google.genai import types
from google.genai import errors
import time
from dotenv import load_dotenv
from google import genai
import os
import random

# The only necessary information
y_var = "Default Next 12"
date_col = "Period"
OOS_start = "2012-01-01"

def explore_data(df):
    df = binary_lag_selection(df)
    df = binary_multicollinearity(df)
    df = numeric_lag_selection(df)
    df = numeric_multicollinearity(df)

    return df

def linearize_data(df):
    numeric_cols = get_numeric_cols(df)
    for col in numeric_cols:
        log_odds = bin_table(df.loc[df[date_col]<OOS_start,:],col)
        result = analyze_linearity(variable=col,bin_table=log_odds)
        print(f"Linearity assessment for {col}: {result.linearity_assessment}, {result.relationship_pattern}")
        print(f"{result.observed_pattern}")
        print(f"Apply {result.recommended_transformation} transformation")
        df = apply_transformation(df,result)

    return df


def binary_lag_selection(df):
    binary_cols = get_binary_cols(df)

    print(f"Choosing binary lag columns")

    # Create groups of lag columns
    groups = defaultdict(list)
    for col in binary_cols:
        parts = col.rsplit(" ", 1)

        # Lag columns are identified by having a number as the final word
        if len(parts) == 2 and parts[1].isnumeric():
            groups[parts[0]].append(col)

    # For each group, select best lag column
    for group, col_list in groups.items():
        max_sep = 0
        max_sep_index = 0

        for i in range(len(col_list)):
            # Best lag column provides greatest log-odds separation between defaults and non-defaults
            sep = binary_log_odds_sep(df.loc[df[date_col]<OOS_start,:],col_list[i])
            if sep > max_sep:
                max_sep = sep
                max_sep_index = i

        print(f"Best lag column for {group} is {col_list[max_sep_index]}")
        for col in col_list:
            if col != col_list[max_sep_index]:
                binary_cols.remove(col)
                print(f"Removing {col}")

    numeric_cols = get_numeric_cols(df)
    return df.loc[:,numeric_cols + binary_cols + [y_var,date_col]]


def binary_multicollinearity(df):
    binary_cols = get_binary_cols(df)

    removed_cols = []
    for i in binary_cols:
        if i in removed_cols:
            continue
        for j in binary_cols:
            if j in removed_cols or i==j:
                continue

            jaccard = jaccard_score(df.loc[df["Period"]<OOS_start,i],df.loc[df["Period"]<OOS_start,j])
            if jaccard >= 0.8:
                print(f"Jaccard similarity between {i} and {j} is {jaccard}")
                print(f"Removing {j}")
                removed_cols.append(j)

    if removed_cols == []:
        print("No binary columns removed due to high Jaccard similarity")
    else:
        for col in removed_cols:
            binary_cols.remove(col)

    numeric_cols = get_numeric_cols(df)
    return df.loc[:,numeric_cols + binary_cols + [y_var,date_col]]

def numeric_lag_selection(df):
    numeric_cols = get_numeric_cols(df)

    print(f"Choosing numeric lag columns")

    # Create groups of lag columns
    groups = defaultdict(list)
    for col in numeric_cols:
        parts = col.rsplit(" ", 1)

        if len(parts) == 2 and parts[1].isnumeric():
            groups[parts[0]].append(col)




    for group, col_list in groups.items():
        # Choose lag with lowest correlation with non-lag variables
        min_max_corr = 1
        min_max_corr_index = 0
        other_cols = list(set(numeric_cols) - set(col_list))

        for i in range(len(col_list)):
            max_corr = 0
            for other_col in other_cols:
                corr = abs(np.corrcoef(df.loc[df["Period"]<OOS_start,col_list[i]],df.loc[df["Period"]<OOS_start,other_col])[0,1])
                if corr > max_corr:
                    max_corr = corr

            if max_corr < min_max_corr:
                min_max_corr = max_corr
                min_max_corr_index = i
            

        print(f"Best lag column for {group} is {col_list[min_max_corr_index]}")
        for col in col_list:
            if col != col_list[min_max_corr_index]:
                numeric_cols.remove(col)
                print(f"Removing {col}")

    binary_cols = get_binary_cols(df)
    return df.loc[:,numeric_cols + binary_cols + [y_var,date_col]]


def numeric_multicollinearity(df):
    numeric_cols = get_numeric_cols(df)

    removed_cols = []
    for i in numeric_cols:
        if i in removed_cols:
            continue
        for j in numeric_cols:
            if j in removed_cols or i==j:
                continue
            corr = abs(np.corrcoef(df.loc[df["Period"]<"2012-01-01",i],df.loc[df["Period"]<"2012-01-01",j])[0,1])
            if corr >= 0.8:
                print(f"Absolute correlation between {i} and {j} is {corr}")
                print(f"Removing {j}")
                removed_cols.append(j)

    if removed_cols == []:
        print("No numeric columns removed due to multicollinearity")
    else:
        for col in removed_cols:
            numeric_cols.remove(col)

    binary_cols = get_binary_cols(df)
    return df.loc[:,numeric_cols + binary_cols + [y_var,date_col]]

def get_numeric_cols(df):
    binary_cols = get_binary_cols(df)

    return (df.columns[df.apply(lambda x: pd.api.types.is_numeric_dtype(x),axis=0)]
              .drop(y_var)
              .drop(binary_cols)
              .to_numpy()
              .tolist())

def get_binary_cols(df):
    return (df.columns[df.isin([0,1]).all(axis=0)]
              .drop(y_var)
              .to_numpy()
              .tolist())


def binary_log_odds_sep(df,x_var):
    log_odds = (df.groupby(x_var).agg(default_sum =(y_var,"sum"),
                                      default_count = (y_var,"count"))
                  .reset_index())
    
    log_odds["log odds ratio"] = log_odds.apply(lambda x: math.log(x["default_sum"]/x["default_count"]) - 
                                                          math.log(1 - (x["default_sum"]/x["default_count"])), axis=1)
    
    return abs(log_odds.loc[(log_odds[x_var]==1),"log odds ratio"].values[0] - 
               log_odds.loc[(log_odds[x_var]==0),"log odds ratio"].values[0])

def bin_table(df,x_var):
    df = df[[x_var,y_var]].copy()
    df["bin"] = pd.cut(df[x_var],50)
    df["left_edge"] = df["bin"].apply(lambda x:str(x).split(", ")[0].replace("(","")).astype(float)
    df["right_edge"] = df["bin"].apply(lambda x:str(x).split(", ")[1].replace("]","")).astype(float)
    
    log_odds = (df.groupby("bin",observed=False).agg(n_defaults =(y_var,"sum"),
                                                 n_obs = (y_var,"count"),
                                                 left_bin_edge = ("left_edge","mean"),
                                                 right_bin_edge = ("right_edge","mean"))
                  .reset_index())

    log_odds["bin_midpoint"] = (log_odds["left_bin_edge"] + log_odds["right_bin_edge"])/2
    log_odds["log_odds"] = np.log(log_odds["n_defaults"] + 0.5) - np.log(log_odds["n_obs"] - log_odds["n_defaults"] + 0.5)

    return log_odds



class TransformationParameters(BaseModel):
    power: Optional[float] = None
    constant: Optional[float] = None
    knot: Optional[float] = None

class TransformationRecommendation(BaseModel):
    variable_name: str

    # Observed relationship
    linearity_assessment: Literal[
        "Linear",
        "Nonlinear",
        "Unclear"
    ]

    relationship_pattern: Literal[
        "Increasing",
        "Decreasing",
        "U-shaped",
        "Inverted U-shaped",
        "Irregular",
        "No relationship",
        "Unclear"
    ]

    observed_pattern: str

    # Recommended transformation
    recommended_transformation: Literal[
        "identity",
        "log",
        "sqrt",
        "power",
        "reciprocal",
        "hinge"
    ]

    generated_columns: list[str]

    parameters: TransformationParameters

    joint_mapping_injective: bool

    reasoning: str

    confidence: Literal["Low", "Medium", "High"]

    additional_checks: list[str]



def analyze_linearity(variable, bin_table):

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)

    # Convert pandas table to JSON
    bin_data = json.loads(bin_table.to_json(orient="records"))

    prompt = f"""
    You are an expert credit risk modeller specializing
    in mortgage probability of default modelling.

    Analyze the following binned log-odds data for the variable {variable}:

    {bin_data}

    Choose the most appropriate transformation from this predefined library:

    1. identity:
        Keep the original variable unchanged.

    2. log:
        Generate log1p(x).

    3. sqrt:
        Generate sqrt(x).

    4. power:
        Generate x raised to one of these powers: 0.5, 1.5, or 2.

    5. reciprocal:
        Generate 1 / (x + c), where c must be a positive constant.

    6. hinge:
        Generate two columns:
        min(x, k) and max(x - k, 0).

    IMPORTANT CONSTRAINTS:

    - Only recommend transformations from this library.
    - Prefer simple transformations implementable with standard pandas/numpy operations.
    - If multiple columns are generated, their combined mapping must be injective:
    distinct original values must produce distinct feature vectors.
    - Do not recommend arbitrary polynomials, unrestricted splines,
    custom functions, or specialized libraries.
    - Recommend identity if the evidence does not justify a transformation.
    - Do not assume a relationship is nonlinear merely because the bins
    fluctuate. Consider bin sample sizes and instability.
    - Do not invent numerical patterns or knot locations unsupported
    by the supplied data.
    - Treat confidence as a qualitative assessment, not a statistical probability.

    Return ONLY valid JSON with this structure:

    {{
        "variable_name": {variable},
        "recommended_transformation": "identity | log | sqrt | power | reciprocal | hinge",
        "parameters": {{
            "power": null,
            "constant": null,
            "knot": null
        }},
        "generated_columns": ["column_name_1", "column_name_2"],
        "joint_mapping_injective": true,
        "reasoning": "Explanation based on the supplied binned data",
        "confidence": "Low | Medium | High",
        "additional_checks": []
    }}

    For parameters that are not relevant, return null.

    In addition to recommending a transformation, assess the observed
    relationship between the predictor and the log-odds of default.

    Return:

    - linearity_assessment:
    Whether the relationship appears linear, nonlinear, or unclear.

    - relationship_pattern:
    The overall observed shape of the relationship.

    - observed_pattern:
    A detailed description of how the log-odds change across the
    predictor's range. Mention relevant turning points, ranges,
    and potential irregularities.

    Base your assessment strictly on the supplied binned data.
    Do not interpret fluctuations in bins with small sample sizes
    as reliable patterns. Distinguish observed patterns from
    possible explanations for those patterns.
    """

    max_retries = 10
    for attempt in range(max_retries):

        try:
            response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TransformationRecommendation
            )
            )

            return response.parsed

        except errors.ServerError as e:

            if e.code != 503 or attempt == max_retries - 1:
                raise

            wait = min(4 ** attempt, 30) + random.uniform(0, 1)

            print(f"Gemini unavailable. Retrying in {wait:.1f}s...")
            time.sleep(wait)

def apply_transformation(df, recommendation):
    numeric_cols = get_numeric_cols(df)
    binary_cols = get_binary_cols(df)

    variable = recommendation.variable_name
    transformation = recommendation.recommended_transformation
    params = recommendation.parameters
    columns = recommendation.generated_columns

    x = df[variable]

    if not recommendation.joint_mapping_injective:
        raise ValueError("Transformation does not preserve the original variable's information.")

    if transformation == "identity":
        return df

    elif transformation == "log":
        if (x < 0).any():
            raise ValueError("Log1p transformation requires values >= 0.")

        df[columns[0]] = np.log1p(x)
        numeric_cols.append(columns[0])
        numeric_cols.remove(variable)

    elif transformation == "sqrt":
        if (x < 0).any():
            raise ValueError("Square root transformation requires values >= 0.")

        df[columns[0]] = np.sqrt(x)
        numeric_cols.append(columns[0])
        numeric_cols.remove(variable)

    elif transformation == "power":
        power = params.power

        if power is None:
            raise ValueError("Missing power parameter.")

        df[columns[0]] = x ** power
        numeric_cols.append(columns[0])
        numeric_cols.remove(variable)

    elif transformation == "reciprocal":
        constant = params.constant

        if constant is None or (x + constant <= 0).any():
            raise ValueError("Invalid reciprocal constant.")

        df[columns[0]] = 1 / (x + constant)
        numeric_cols.append(columns[0])
        numeric_cols.remove(variable)

    elif transformation == "hinge":
        knot = params.knot

        if knot is None or len(columns) != 2:
            raise ValueError("Invalid hinge parameters.")

        df[columns[0]] = x.clip(upper=knot)
        df[columns[1]] = (x - knot).clip(lower=0)
        numeric_cols.append(columns[0])
        numeric_cols.append(columns[1])
        numeric_cols.remove(variable)


    else:
        raise ValueError(f"Unsupported transformation: {transformation} for {variable}")

    return df.loc[:,numeric_cols + binary_cols + [y_var,date_col]]