import pandas as pd
import numpy as np
import datetime

mydateparser = lambda x: datetime.datetime.strptime(x, "%d.%m.%Y %H:%M:%S.%f")
mydateparser_svm = lambda x: datetime.datetime.strptime(x, "%d/%m/%Y")

time_range = pd.date_range("00:00", "16:30", freq="30min").time

# Vector with prices 30 minutes resampled per day
vector_prices_UP = pd.DataFrame(index=time_range)
vector_prices_DOWN = pd.DataFrame(index=time_range)
vector_prices_SIDE = pd.DataFrame(index=time_range)
vector_return_rates_UP = pd.DataFrame(index=time_range)
vector_return_rates_DOWN = pd.DataFrame(index=time_range)
vector_return_rates_SIDE = pd.DataFrame(index=time_range)
vector_IWMA_UP = pd.DataFrame(index=time_range)
vector_IWMA_DOWN = pd.DataFrame(index=time_range)
vector_IWMA_SIDE = pd.DataFrame(index=time_range)

svm_zones = pd.read_csv('Data\EURUSD\EURUSD_DAY_ZONES.csv', index_col=0, parse_dates=True, date_parser=mydateparser_svm)
for i in range(2010, 2020):
    print("Year= %d" % i);
    raw_price = pd.read_csv('Data\EURUSD\EURUSD_1M_%d.csv' % i, index_col=0, parse_dates=True, date_parser=mydateparser)

    for index_raw, values_raw in raw_price.iterrows():
        #Once per day
        if index_raw.time() == datetime.time(0,0,0) and not(index_raw.date().day == 1 and index_raw.date().month == 1):
            day = index_raw.strftime('%Y-%m-%d') #Current day
            day_before = (index_raw - datetime.timedelta(days=1)).strftime('%Y-%m-%d') #Day before
            points_n = 0
            points_sum = 0

            # Price that day
            price_day = raw_price.loc[day]['Close']
            price_day_before = raw_price.loc[day_before]['Close']
            # Price that day resampled
            price_day_resampled = raw_price.loc[day]['Close'].resample('30Min', label='right').mean().round(6)

            #Zone that day
            zone = svm_zones.loc[day]['ZONE']

            if zone == 1:  #BULLISH
                #Iterate over index times and fill vector for current day
                for index_v, values_v in vector_prices_UP.iterrows():
                    if index_v == datetime.time(0, 0, 0):
                        vector_prices_UP.at[index_v, day] = price_day.at[index_v]
                        vector_return_rates_UP.at[index_v, day] = np.log(
                            price_day.at[index_v] / price_day_before.at[datetime.time(23, 30, 0)])
                    elif index_v == datetime.time(0, 30, 0):
                        vector_prices_UP.at[index_v, day] = price_day_resampled.at[index_v]
                        vector_return_rates_UP.at[index_v, day] = np.log(
                            price_day_resampled.at[index_v] / price_day.at[datetime.time(0, 0, 0)])
                    else:
                        vector_prices_UP.at[index_v, day] = price_day_resampled.at[index_v]
                        index_int = price_day_resampled.index.get_loc(index_v)
                        vector_return_rates_UP.at[index_v, day] = np.log(
                            price_day_resampled.at[index_v] / price_day_resampled.iat[index_int[0] - 1])

                    # Total to calculate IWMA
                    points_sum += vector_return_rates_UP.at[index_v, day]
                    points_n += 1
                    vector_IWMA_UP.at[index_v, day] = points_sum / points_n
            elif zone == 0:  #SIDEWAYS
                # Iterate over index times and fill vector for current day
                for index_v, values_v in vector_prices_SIDE.iterrows():
                    if index_v == datetime.time(0, 0, 0):
                        vector_prices_SIDE.at[index_v, day] = price_day.at[index_v]
                        vector_return_rates_SIDE.at[index_v, day] = np.log(
                            price_day.at[index_v] / price_day_before.at[datetime.time(23, 30, 0)])
                    elif index_v == datetime.time(0, 30, 0):
                        vector_prices_SIDE.at[index_v, day] = price_day_resampled.at[index_v]
                        vector_return_rates_SIDE.at[index_v, day] = np.log(
                            price_day_resampled.at[index_v] / price_day.at[datetime.time(0, 0, 0)])
                    else:
                        vector_prices_SIDE.at[index_v, day] = price_day_resampled.at[index_v]
                        index_int = price_day_resampled.index.get_loc(index_v)
                        vector_return_rates_SIDE.at[index_v, day] = np.log(
                            price_day_resampled.at[index_v] / price_day_resampled.iat[index_int[0] - 1])

                    # Total to calculate IWMA
                    points_sum += vector_return_rates_SIDE.at[index_v, day]
                    points_n += 1
                    vector_IWMA_SIDE.at[index_v, day] = points_sum / points_n
            elif zone == -1:   #BEARISH
                # Iterate over index times and fill vector for current day
                for index_v, values_v in vector_prices_DOWN.iterrows():
                    if index_v == datetime.time(0, 0, 0):
                        vector_prices_DOWN.at[index_v, day] = price_day.at[index_v]
                        vector_return_rates_DOWN.at[index_v, day] = np.log(
                            price_day.at[index_v] / price_day_before.at[datetime.time(23, 30, 0)])
                    elif index_v == datetime.time(0, 30, 0):
                        vector_prices_DOWN.at[index_v, day] = price_day_resampled.at[index_v]
                        vector_return_rates_DOWN.at[index_v, day] = np.log(
                            price_day_resampled.at[index_v] / price_day.at[datetime.time(0, 0, 0)])
                    else:
                        vector_prices_DOWN.at[index_v, day] = price_day_resampled.at[index_v]
                        index_int = price_day_resampled.index.get_loc(index_v)
                        vector_return_rates_DOWN.at[index_v, day] = np.log(
                            price_day_resampled.at[index_v] / price_day_resampled.iat[index_int[0] - 1])

                    # Total to calculate IWMA
                    points_sum += vector_return_rates_DOWN.at[index_v, day]
                    points_n += 1
                    vector_IWMA_DOWN.at[index_v, day] = points_sum / points_n
            else:
                print('\n')
                print("ERROR!!!!")
                print('\n')



display(vector_prices_UP)
display(vector_return_rates_UP)
display(vector_IWMA_UP)
vector_IWMA_UP.to_csv(r'Data\EURUSD\Vectors30MIN\IWMA_UP.csv')
vector_prices_UP.to_csv(r'Data\EURUSD\Vectors30MIN\prices_UP.csv')
display(vector_prices_SIDE)
display(vector_return_rates_SIDE)
display(vector_IWMA_SIDE)
vector_IWMA_SIDE.to_csv(r'Data\EURUSD\Vectors30MIN\IWMA_SIDE.csv')
vector_prices_SIDE.to_csv(r'Data\EURUSD\Vectors30MIN\prices_SIDE.csv')
display(vector_prices_DOWN)
display(vector_return_rates_DOWN)
display(vector_IWMA_DOWN)
vector_IWMA_DOWN.to_csv(r'Data\EURUSD\Vectors30MIN\IWMA_DOWN.csv')
vector_prices_DOWN.to_csv(r'Data\EURUSD\Vectors30MIN\prices_DOWN.csv')

# import plotly
# import plotly.graph_objs as go
# from plotly.offline import iplot
# plotly.offline.init_notebook_mode()
#
# trace1 = go.Scatter(x=vector_prices.index,y=vector_prices['2017-01-02'],name = '2Jan')
# trace2 = go.Scatter(x=vector_prices.index,y=vector_prices['2017-01-03'],name = '3Jan')
# trace3 = go.Scatter(x=vector_prices.index,y=vector_prices['2017-01-04'],name = '4Jan')
# trace4 = go.Scatter(x=vector_prices.index,y=vector_prices['2017-01-05'],name = '5Jan')
# trace5 = go.Scatter(x=vector_prices.index,y=vector_prices['2017-01-06'],name = '6Jan')
# layout = go.Layout(
#     title='EURUSD',
#     xaxis=dict(title='Time'),
#     yaxis=dict(title='Price')
#     )
#
# fig = dict(data=[trace1, trace2, trace3, trace4, trace5], layout=layout)
# iplot(fig)
#
# LNtrace1 = go.Scatter(x=vector_return_rates.index,y=vector_return_rates['2017-01-02'],name = '2Jan')
# LNtrace2 = go.Scatter(x=vector_return_rates.index,y=vector_return_rates['2017-01-03'],name = '3Jan')
# LNtrace3 = go.Scatter(x=vector_return_rates.index,y=vector_return_rates['2017-01-04'],name = '4Jan')
# LNtrace4 = go.Scatter(x=vector_return_rates.index,y=vector_return_rates['2017-01-05'],name = '5Jan')
# LNtrace5 = go.Scatter(x=vector_return_rates.index,y=vector_return_rates['2017-01-06'],name = '6Jan')
#
# LNfig = dict(data=[LNtrace1, LNtrace2, LNtrace3, LNtrace4, LNtrace5], layout=layout)
# iplot(LNfig)
#
#
# IWtrace1 = go.Scatter(x=vector_IWMA.index,y=vector_IWMA['2017-01-02'],name = '2Jan')
# IWtrace2 = go.Scatter(x=vector_IWMA.index,y=vector_IWMA['2017-01-03'],name = '3Jan')
# IWtrace3 = go.Scatter(x=vector_IWMA.index,y=vector_IWMA['2017-01-04'],name = '4Jan')
# IWtrace4 = go.Scatter(x=vector_IWMA.index,y=vector_IWMA['2017-01-05'],name = '5Jan')
# IWtrace5 = go.Scatter(x=vector_IWMA.index,y=vector_IWMA['2017-01-06'],name = '6Jan')
#
# IWfig = dict(data=[IWtrace1, IWtrace2, IWtrace3, IWtrace4, IWtrace5], layout=layout)
# iplot(IWfig)