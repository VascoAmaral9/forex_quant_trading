import pandas as pd
# pd.set_option('display.max_rows', None)
# pd.set_option('display.max_columns', None)
import numpy as np
import datetime

mydateparser = lambda x: datetime.datetime.strptime(x, "%d.%m.%Y %H:%M:%S.%f")
mydateparser_day = lambda x: datetime.datetime.strptime(x, "%d/%m/%Y")

vector_days = pd.DataFrame(columns=['Price', 'Zone'])
vector_final = pd.DataFrame()

svm_zones = pd.read_csv('Data\EURUSD\EURUSD_DAY_ZONES.csv', index_col=0, parse_dates=True, date_parser=mydateparser_day)

for i in range(2004, 2020):
    print("Year= %d" % i);
    raw_price = pd.read_csv('Data\EURUSD\EURUSD_1M_%d.csv' % i, index_col=0, parse_dates=True, date_parser=mydateparser)

    for index_raw, values_raw in raw_price.iterrows():
        #Once per day
        if index_raw.time() == datetime.time(12,00,0) and not(index_raw.date().day == 1 and index_raw.date().month == 1): #Price that day at 12:00
            day = index_raw.strftime('%Y-%m-%d') #Current day
            zone = svm_zones.loc[day]['ZONE']  # Zone that day
            price_day = raw_price.loc[index_raw]['Close'].round(3) # Price that day
            #Fill vector with new day
            vector_days.at[day] = [price_day, zone]

N = 66
for x in range(0, N):
    vector_final['Price{}'.format(x)] = vector_days['Price'].shift(x)
vector_final['Zone'] = vector_days['Zone']
vector_final = vector_final.iloc[N-1:]

display(vector_final)
vector_final.to_csv(r'Data\EURUSD\VectorsSVM\prices_zones.csv')