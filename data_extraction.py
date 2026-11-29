import pandas as pd
import numpy as np
import pandas_datareader.data as pdr
from pandas.tseries.offsets import DateOffset
from sklearn.linear_model import LinearRegression
import sqlite3

macro_series=["INDPRO","CPIAUCSL","FEDFUNDS","GS5","UNRATE"]

def freddie_mac_data(raw_path,yearly_sampled_loans=2000,end_year=2026):
    rng = np.random.default_rng(42)

    # Headers are in a separate file
    orig_headers = (pd.read_excel(f"{raw_path}/file_layout_july_2026.xlsx",sheet_name="Origination Data File",header=1,dtype=object)
                    .iloc[:,1])
    perf_headers = (pd.read_excel(f"{raw_path}/file_layout_july_2026.xlsx",sheet_name="Monthly Performance Data File",header=1,dtype=object)
                    .iloc[:,1])

    df = pd.DataFrame()

    orig_cols = ["Loan Identifier","Original UPB","Postal Code","Classic FICO®","Occupancy Status","Original Interest Rate",
                    "Original Debt-to-Income (DTI) Ratio","Original Loan-to-Value (LTV)",
                    "First Time Homebuyer Indicator","HARP Indicator","First Payment Date"]
    perf_cols = ["Loan Identifier","Period","Current Actual UPB","Current Loan Delinquency Status","Loan Age","Modification Flag",
                    "Zero Balance Code","Payment Deferral Flag","Estimated Loan-to-Value (ELTV)",
                    "Delinquency Due to Disaster","Borrower Assistance Plan"]

    for i in range(1999,(end_year+1)):
        # Due to memory limitations, we only sample some of the loans
        orig_data = (pd.read_csv(f"{raw_path}/sample_orig_{i}.txt",sep="|",header=None,dtype=object)
                    .rename(columns=orig_headers)
                    .loc[:,orig_cols]
                    .sample(n=yearly_sampled_loans,random_state=rng))
        perf_data = (pd.read_csv(f"{raw_path}/sample_perf_{i}.txt",sep="|",header=None,dtype=object)
                    .rename(columns=perf_headers)
                    .loc[:,perf_cols])

        df = pd.concat([df,orig_data.merge(perf_data,how="inner",on="Loan Identifier")])

    return df

def clean_freddie_mac(df):
    df = df.copy()

    # Freddie Mac uses various values to denote missing information
    df.loc[df["Classic FICO®"]=="9999","Classic FICO®"] = pd.NA
    df.loc[df["First Time Homebuyer Indicator"]=="9","First Time Homebuyer Indicator"] = pd.NA
    df.loc[df["Occupancy Status"]=="9","Occupancy Status"] = pd.NA
    df.loc[df["Original Debt-to-Income (DTI) Ratio"]=="999","Original Debt-to-Income (DTI) Ratio"] = pd.NA
    df.loc[df["Original Loan-to-Value (LTV)"]=="999","Original Loan-to-Value (LTV)"] = pd.NA
    df.loc[df["Postal Code"]=="000","Postal Code"] = pd.NA
    df.loc[df["Estimated Loan-to-Value (ELTV)"]=="999","Estimated Loan-to-Value (ELTV)"] = pd.NA

    # Drop missing from columns we cannot extrapolate
    df.dropna(subset=["Postal Code","Original Loan-to-Value (LTV)","Occupancy Status","Classic FICO®"],
                inplace=True)

    # Certain columns have missing values to represent the negative
    df.loc[df["First Time Homebuyer Indicator"].isna(),"First Time Homebuyer Indicator"] = "No"
    df.loc[df["Borrower Assistance Plan"].isna(),"Borrower Assistance Plan"] = "No"
    df.loc[df["Delinquency Due to Disaster"].isna(),"Delinquency Due to Disaster"] = "No"
    df.loc[df["Modification Flag"].isna(),"Modification Flag"] = "No"
    df.loc[df["Payment Deferral Flag"].isna(),"Payment Deferral Flag"] = "No"
    df.loc[df["Zero Balance Code"].isna(),"Zero Balance Code"] ="No"

    # Date columns
    df["Period"] = pd.to_datetime(df["Period"],format="%Y%m")
    df["First Payment Date"] = pd.to_datetime(df["First Payment Date"],format="%Y%m")

    # Numeric Columns
    numeric_cols = ["Original UPB","Classic FICO®","Original Interest Rate",
                    "Original Debt-to-Income (DTI) Ratio","Original Loan-to-Value (LTV)",
                    "Current Actual UPB","Loan Age","Estimated Loan-to-Value (ELTV)"]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Binary Columns
    df["Primary Residence"] = (df["Occupancy Status"]=="P").astype(int)
    df["Borrower Assistance Plan"] = (df["Borrower Assistance Plan"].isin(["F","R","T"])).astype(int)
    df["Payment Deferral Flag"] = (df["Payment Deferral Flag"] == "C").astype(int)
    df["First Time Homebuyer Indicator"] = (df["First Time Homebuyer Indicator"] == "Y").astype(int)
    df["HARP Indicator"] = (df["HARP Indicator"] == "Y").astype(int)
    df["Modification Flag"] = (df["Modification Flag"] == "Y").astype(int)
    df["Delinquency Due to Disaster"] = (df["Delinquency Due to Disaster"] == "Y").astype(int)

    df.drop(columns=["Occupancy Status"],inplace=True)

    return df

def create_y_var(df):
    df = df.copy()

    df["Default"] = (~df["Current Loan Delinquency Status"].isin(["00", "01", "02", "XX"])
                    | df["Zero Balance Code"].isin(["03", "09"])
                    |(df["Delinquency Due to Disaster"] == 1)
                    |(df["Modification Flag"] == 1)
                    |(df["Payment Deferral Flag"] == 1)
                    |(df["Borrower Assistance Plan"] == 1))

    # Delete all observations following and including when default happens
    first_default = df.groupby("Loan Identifier").apply(lambda x: x.loc[x["Default"] == True,"Period"].min(),include_groups=False)
    df["First Default Date"] = df["Loan Identifier"].map(first_default)
    df = df.loc[(df["Period"] < df["First Default Date"]) | (df["First Default Date"].isna()),:]

    df["Default Next 12"] = (df.apply(lambda x: x["Period"] >= (x["First Default Date"] - pd.tseries.offsets.DateOffset(months=12)),axis=1)
                               .astype(int))

    return df.drop(columns=["Current Loan Delinquency Status","Zero Balance Code",
                            "Delinquency Due to Disaster","Modification Flag",
                            "Payment Deferral Flag","Borrower Assistance Plan","Default",
                            "First Default Date"])


def hpi_data():
    hpi = (pd.read_excel("raw data/hpi_at_3zip.xlsx",skiprows=4,dtype={"Three-Digit ZIP Code":"string"})
         .rename(columns={"Three-Digit ZIP Code":"Postal Code"})
         .sort_values(by=["Postal Code","Year","Quarter"]))
    hpi["Postal Code"] = hpi["Postal Code"].str.zfill(3)

    hpi["HPI lag"] = hpi.groupby("Postal Code")["Index (NSA)"].shift(1)

    hpi = hpi.dropna(subset=["HPI lag"])

    # Expand each quarterly observation into three monthly observations
    monthly = hpi.loc[hpi.index.repeat(3)].copy()

    monthly["Quarter Month"] = np.tile([1, 2, 3], len(hpi))

    monthly["Housing Index"] = monthly["HPI lag"]+ (monthly["Index (NSA)"] - monthly["HPI lag"]) * monthly["Quarter Month"] / 3

    month = (monthly["Quarter"] - 1) * 3 + monthly["Quarter Month"]

    monthly["Period"] = pd.to_datetime(dict(year=monthly["Year"],month=month,day=1))

    return monthly[["Period", "Postal Code", "Housing Index"]]

def macro_data(start_date,end_date):
    # Variables: real GDP proxy, CPI, Credit card borrowing rate (fed funds rate),
    # car loans rate (5-year rate), unemployment rate, all in monthly terms
    macro = (pdr.DataReader(macro_series, "fred", start_date, end_date)
                .reset_index()
                .rename(columns={"DATE":"Period"}))

    macro["Period"] = pd.to_datetime(macro["Period"],format="%d-%m-%Y")

    macro["CPIAUCSL"] = macro["CPIAUCSL"].interpolate(method="linear", limit_area="inside")
    macro["UNRATE"] = macro["UNRATE"].interpolate(method="linear", limit_area="inside")

    macro["INDPRO change"] = macro["INDPRO"].pct_change(fill_method=None) * 100
    macro["CPI change"] = macro["CPIAUCSL"].pct_change(fill_method=None) * 100

    macro.drop(columns=["INDPRO","CPIAUCSL"],inplace=True)

    # Due to potential delay between sustained cost-of-living shock and technical default, variables are lagged
    macro_3 = macro.loc[:,macro.columns != "Period"].rolling(window=3).mean().add_suffix(" 3",axis=1)
    macro_6 = macro.loc[:,macro.columns != "Period"].rolling(window=6).mean().add_suffix(" 6",axis=1)
    macro_9 = macro.loc[:,macro.columns != "Period"].rolling(window=9).mean().add_suffix(" 9",axis=1)

    macro = macro.loc[:,"Period"]
    return pd.concat([macro,macro_3,macro_6,macro_9],axis=1)

def FEMA_data():
    housing_assistance = (pd.read_csv("raw data/HousingAssistanceOwners.csv",dtype={"zipCode":"string"})
                            .loc[:,["disasterNumber","zipCode","totalInspected","femaInspectedDamageBetween1And10000",
                                    "femaInspectedDamageBetween10001And20000","femaInspectedDamageBetween20001And30000",
                                    "femaInspectedDamageGreaterThan30000","approvedForFemaAssistance","repairReplaceAmount",
                                    "totalDamage"]])

    # FEMA disaster data has information up to 5-digit zipcodes, while our mortgage data has only 3-digit zipcodes
    housing_assistance["Postal Code"] = housing_assistance["zipCode"].apply(lambda x: x[0:3])
    housing_assistance = housing_assistance.groupby(["disasterNumber","Postal Code"]).sum().reset_index()

    # To avoid division by zero or small-sample variance, observations are removed
    housing_assistance = housing_assistance.loc[(housing_assistance["totalInspected"] >= 30) &
                                                (housing_assistance["approvedForFemaAssistance"] >= 30),:]

    housing_assistance["femaInspectedDamageGreaterThan0"] = (housing_assistance["femaInspectedDamageBetween1And10000"] + 
            housing_assistance["femaInspectedDamageBetween10001And20000"] + housing_assistance["femaInspectedDamageBetween20001And30000"] +
            housing_assistance["femaInspectedDamageGreaterThan30000"])

    # Extreme disasters are determined by looking at 3 extreme disasters pre-2012, computing the proportion of inspections resulting
    # in more than $30000 worth of damage aggregated across all zipcodes, and taking the smallest of the 3 numbers as the threshold
    # Hurricane Katrina, Hurricane Ike, 2011 Super Tornado
    # Thresholds are applied at the disaster, 3-digit zipcode level
    examples = (housing_assistance.loc[((housing_assistance["disasterNumber"] == 1603) | 
                                    (housing_assistance["disasterNumber"] == 1791) | 
                                    (housing_assistance["disasterNumber"] == 1971)),:]
                                .groupby("disasterNumber")
                                .sum()
                                .reset_index())

    housing_assistance["Extreme Disaster"] = (((housing_assistance["femaInspectedDamageGreaterThan30000"] / housing_assistance["totalInspected"]) >=
                                               ((examples["femaInspectedDamageGreaterThan30000"] / examples["totalInspected"]).min())
                                              ).astype(int))

    # Moderate disaster are events where at least 20 percent of house inspections resulted in damage > 0, 
    # following https://www.tandfonline.com/doi/full/10.1080/10527001.2020.1838172#d1e376, that aren't extreme disasters
    housing_assistance["Moderate Disaster"] = ((((housing_assistance["femaInspectedDamageGreaterThan0"] / housing_assistance["totalInspected"]) 
                                                >= 0.2) & (housing_assistance["Extreme Disaster"]==0)
                                               ).astype(int))
    housing_assistance = housing_assistance.loc[(housing_assistance["Moderate Disaster"]==1) | (housing_assistance["Extreme Disaster"]==1),:]

    housing_assistance = housing_assistance.loc[:,["disasterNumber","Postal Code","Extreme Disaster","Moderate Disaster"]]

    # Extract information about when a disaster took place
    disasters = (pd.read_csv("raw data/DisasterDeclarationsSummaries.csv",dtype={"disasterNumber":"string"})
                   .loc[:,["disasterNumber","incidentBeginDate","incidentEndDate"]]
                   .drop_duplicates())

    disasters["incidentEndDate"] = disasters["incidentEndDate"].fillna(disasters["incidentBeginDate"])
    disasters["incidentBeginDate"] = pd.to_datetime(disasters["incidentBeginDate"].apply(lambda x: x[0:10]))
    disasters["incidentEndDate"] = pd.to_datetime(disasters["incidentEndDate"].apply(lambda x: x[0:10]))

    disaster_times = []
    # Create monthly observations based on the months a disaster took place over
    for _,row in disasters.iterrows():
            month_range = pd.date_range(start=row["incidentBeginDate"].replace(day=1), end=row["incidentEndDate"].replace(day=1), freq="MS")

            for date in month_range:
                    disaster_times.append({"disasterNumber": int(row["disasterNumber"]),"Period": date})

    disaster_times = pd.DataFrame(disaster_times).drop_duplicates()
    disaster_times["Period"] = pd.to_datetime(disaster_times["Period"])

    # Create at most one observation per postcode and month
    housing_assistance = (pd.merge(housing_assistance,disaster_times,on=["disasterNumber"],how="left")
                        .drop(columns=["disasterNumber"])
                        .groupby(["Period","Postal Code"])
                        .agg({"Moderate Disaster":"max","Extreme Disaster":"max"})
                        .reset_index())

    housing_assistance.loc[(housing_assistance["Moderate Disaster"]==1) & (housing_assistance["Extreme Disaster"]==1),"Moderate Disaster"] = 0

    # Variables indicating whether a disaster occurred in last x months are helpful
    # due to potential delay before disaster and mortgage default/assistance provision
    moderate_cols = ["Moderate Disaster"]
    extreme_cols = ["Extreme Disaster"]
    df_0 = housing_assistance.copy()
    for lag in range(1,9):
            df_lag = (df_0.copy()
                                    .rename(columns={"Moderate Disaster":f"Moderate Disaster Lag {lag}",
                                                    "Extreme Disaster":f"Extreme Disaster Lag {lag}"}))
            df_lag["Period"] = df_lag["Period"] + pd.tseries.offsets.DateOffset(months=lag)

            housing_assistance = pd.merge(housing_assistance,df_lag,how="outer",on=["Postal Code","Period"])

            moderate_cols.append(f"Moderate Disaster Lag {lag}")
            extreme_cols.append(f"Extreme Disaster Lag {lag}")
            if lag==2 or lag==5 or lag==8:
                    housing_assistance[f"Moderate Disaster {lag+1}"] = housing_assistance[moderate_cols].max(axis=1)
                    housing_assistance[f"Extreme Disaster {lag+1}"] = housing_assistance[extreme_cols].max(axis=1)

                    # We still want to prevent overlap between extreme and moderate disasters
                    housing_assistance.loc[(housing_assistance[f"Moderate Disaster {lag+1}"]==1) & 
                                        (housing_assistance[f"Extreme Disaster {lag+1}"]==1),f"Moderate Disaster {lag+1}"] = 0


    housing_assistance = housing_assistance[["Period","Postal Code","Moderate Disaster","Extreme Disaster",
                                            "Moderate Disaster 3","Extreme Disaster 3","Moderate Disaster 6",
                                            "Extreme Disaster 6","Moderate Disaster 9","Extreme Disaster 9"]]

    return housing_assistance

# This also doubles as a merge with hpi data
def estimate_LTV(df,hpi):
    # Estimated LTV is an important measure of whether the borrower has an incentive to voluntarily default
    # However, this field is only populated from April 2017
    df = pd.merge(df,hpi,how="left",on=["Period","Postal Code"])

    hpi_copy = hpi.rename(columns={"Period":"First Payment Date","Housing Index":"Origination Housing Index"})

    df = pd.merge(df,hpi_copy,how="left",on=["First Payment Date","Postal Code"])

    df["Computed Property Price"] = (100 * (df["Original UPB"] / df["Original Loan-to-Value (LTV)"]) * 
                                    (df["Housing Index"] / df["Origination Housing Index"]))
    df["Computed LTV"] = (df["Current Actual UPB"] / df["Computed Property Price"]) * 100


    corr = np.corrcoef(df["Estimated Loan-to-Value (ELTV)"],df["Computed LTV"])[0,1]
    print(f"Correlation between Computed LTV and Estimated LTV is {corr}")

    print("Statistics of Computed LTV - Estimated LTV")
    print((df["Computed LTV"] - df["Estimated Loan-to-Value (ELTV)"]).describe())

    df["Estimated Loan-to-Value (ELTV)"] = df["Estimated Loan-to-Value (ELTV)"].fillna(df["Computed LTV"])

    # Note that the HPI dataset does not have indices for 006-009, 102, and 969 which represent Puerto Rico, part of New York, and Guam respectively
    # Also, the dataset is updated up to Q2 2026 so loans originating in Q3 cannot be estimated
    # We remove only those missing values
    return (df.dropna(subset=["Estimated Loan-to-Value (ELTV)"])
              .drop(columns=["Computed Property Price", "Computed LTV", "Original UPB", "Current Actual UPB",
                             "Housing Index", "Origination Housing Index", "First Payment Date"]))

def estimate_DTI(df):
    df = df.copy()
    # Original Debt-to-Income is censored for values above 65%, mainly for loans parts of the HARP (2009-2018) program
    # Data up to 2008 is used to predict those values
    missing_DTI_not_HARP = (df["Original Debt-to-Income (DTI) Ratio"].isna()) & (df["HARP Indicator"] == 0)
    df = df.loc[~missing_DTI_not_HARP,:]


    # Note that only loan origination fields are used to predict a loan origination field
    DTI_train = (df.loc[df["First Payment Date"] < "2009-01-01",
                          ["Loan Identifier","Classic FICO®", "Original Loan-to-Value (LTV)","Original Debt-to-Income (DTI) Ratio"]]
                   .drop_duplicates())

    DTI_test = (df.loc[df["Original Debt-to-Income (DTI) Ratio"].isna() & (df["First Payment Date"] >= "2009-01-01"),
                         ["Loan Identifier","Classic FICO®", "Original Loan-to-Value (LTV)","Original Debt-to-Income (DTI) Ratio"]]
                  .drop_duplicates())

    reg = LinearRegression().fit(DTI_train[["Classic FICO®", "Original Loan-to-Value (LTV)"]],
                                 DTI_train["Original Debt-to-Income (DTI) Ratio"])

    DTI_test.loc[:,"Original Debt-to-Income (DTI) Ratio"] = reg.predict(DTI_test[["Classic FICO®",
                                                                                  "Original Loan-to-Value (LTV)"]])

    DTI_map = DTI_test.set_index("Loan Identifier")["Original Debt-to-Income (DTI) Ratio"]
    df["Original Debt-to-Income (DTI) Ratio"] = (df["Original Debt-to-Income (DTI) Ratio"]
                                                    .fillna(df["Loan Identifier"].map(DTI_map)))

    return df

def extract_data():
    df = freddie_mac_data("raw data",yearly_sampled_loans=2000,end_year=2026)
    df = clean_freddie_mac(df)
    df = create_y_var(df)

    # Fill in missing DTI values using regression
    df = estimate_DTI(df)

    # Fill in missing Estimated LTV values using Housing Price Index
    hpi = hpi_data()
    df = estimate_LTV(df,hpi)

    # Create weather disaster columns
    fema = FEMA_data()
    df = pd.merge(df,fema,on=["Period","Postal Code"],how="left")
    disaster_cols = ["Moderate Disaster","Extreme Disaster","Moderate Disaster 3","Extreme Disaster 3",
                    "Moderate Disaster 6","Extreme Disaster 6","Moderate Disaster 9","Extreme Disaster 9"]
    df[disaster_cols] = df[disaster_cols].fillna(0)
    df.rename(columns={"Moderate Disaster": "Moderate Disaster 1", "Extreme Disaster": "Extreme Disaster 1"},inplace=True)

    # Add macroeconomic variables
    # We will create lags of macroeconomic variables so may need up to 1 year prior data
    start_date = pd.Timestamp(df["Period"].min()) - DateOffset(years=1)
    end_date = pd.Timestamp(df["Period"].max())
    macro = macro_data(start_date=start_date,end_date=end_date)
    df = pd.merge(df,macro,how="left",on=["Period"])

    df = df.loc[:, ~df.columns.isin(["Loan Identifier","Postal Code"])]

    return df

# Not necessary but useful to not rerun everything
def store_data(df,name):
    con = sqlite3.connect(database="data.sqlite")
    (df.to_sql(name=f"{name}", 
               con=con, 
               if_exists="replace",
               index=False)
    )
    con.close()
        

    

    