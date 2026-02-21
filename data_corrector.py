import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

def data_correct(df_train, df_test, prediction_name):
    train_cols = [col for col in df_train.columns if df_train[col].dtype == 'object']
    test_cols = [col for col in df_test.columns if df_test[col].dtype == 'object']
    cat_cols = list(set(train_cols) & set(test_cols))
    
    num_cols = [col for col in df_train.select_dtypes(exclude='object').columns if col != prediction_name]

    for col in num_cols:
        median = df_train[col].median()
        df_train[col] = df_train[col].fillna(median)
        df_test[col] = df_test[col].fillna(median)
        
    
    df_train[cat_cols] = df_train[cat_cols].replace('-', np.nan)
    df_test[cat_cols] = df_test[cat_cols].replace('-', np.nan)

    df_train[cat_cols] = df_train[cat_cols].replace('?', np.nan)
    df_test[cat_cols] = df_test[cat_cols].replace('?', np.nan)

    df_train[cat_cols] = df_train[cat_cols].replace('!', np.nan)
    df_test[cat_cols] = df_test[cat_cols].replace('!', np.nan)

    df_train[cat_cols] = df_train[cat_cols].replace('<', np.nan)
    df_test[cat_cols] = df_test[cat_cols].replace('<', np.nan)
    
    df_train[cat_cols] = df_train[cat_cols].fillna('Unknown')
    df_test[cat_cols] = df_test[cat_cols].fillna('Unknown')
    
    encoder = OrdinalEncoder(
        handle_unknown='use_encoded_value',
        unknown_value=-1
    )
    
    df_train[cat_cols] = encoder.fit_transform(df_train[cat_cols])
    df_test[cat_cols] = encoder.transform(df_test[cat_cols])
    
    print('OK') 


