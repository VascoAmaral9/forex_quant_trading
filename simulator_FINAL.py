import importlib
import pandas as pd
import numpy as np
np.set_printoptions(threshold=np.inf)
import tensorflow as tf
import datetime
#Tunning Constants
import HyperParameters_SIDE as HP
importlib.reload(HP)
import SimulationParameters as SP
importlib.reload(SP)

class Simulation:
    def __init__(self):
        self.accuracyIWMA = 0
        self.total_trades = 0
        self.balance1 = SP.InitialBalance
        self.balance2 = SP.InitialBalance
        self.balance3 = SP.InitialBalance
        self.balance4 = SP.InitialBalance
        self.balanceBH = SP.InitialBalance
        self.balanceSH = SP.InitialBalance
        # self.balance5 = SP.InitialBalance
        self.Balance1 = np.empty([HP.TestingRange])
        self.Balance2 = np.empty([HP.TestingRange])
        self.Balance3 = np.empty([HP.TestingRange])
        self.Balance4 = np.empty([HP.TestingRange])
        self.BalanceBH = np.empty([HP.TestingRange])
        self.BalanceSH = np.empty([HP.TestingRange])
        # self.BalanceBH_nS = np.empty([HP.TestingRange])
        # self.BalanceSH_nS = np.empty([HP.TestingRange])
        # self.Balance5 = np.empty([HP.TestingRange])
        # Strategy 1
        self.accurate_trades1 = 0
        self.accuracyTRADE1 = 0
        self.balance_pips1 = 0
        self.balance_min1 = 0
        self.balance_max1 = 0
        self.longs1 = 0
        self.shorts1 = 0
        # Strategy 2
        self.accurate_trades2 = 0
        self.accuracyTRADE2 = 0
        self.balance_pips2 = 0
        self.balance_min2 = 0
        self.balance_max2 = 0
        self.trades_standby2 = 0
        self.longs2 = 0
        self.shorts2 = 0
        # Strategy 3
        self.accurate_trades3 = 0
        self.accuracyTRADE3 = 0
        self.balance_pips3 = 0
        self.balance_min3 = 0
        self.balance_max3 = 0
        self.trades_standby3 = 0
        self.longs3 = 0
        self.shorts3 = 0
        #Strategy 4
        self.accurate_trades4 = 0
        self.accuracyTRADE4 = 0
        self.balance_pips4 = 0
        self.balance_min4 = 0
        self.balance_max4 = 0
        self.trades_standby4 = 0
        self.longs4 = 0
        self.shorts4 = 0
        # Buy and Hold
        self.balance_pipsBH = 0
        self.balance_minBH = 0
        self.balance_maxBH = 0
        # Sell and Hold
        self.balance_pipsSH = 0
        self.balance_minSH = 0
        self.balance_maxSH = 0
        # #Strategy 5
        # self.accurate_trades5 = 0
        # self.accuracyTRADE5 = 0
        # self.balance_pips5 = 0
        # self.balance_min5 = 0
        # self.balance_max5 = 0
        # self.trades_standby5 = 0


    def new_trade(self, index, profit1, profit2, profit3, profit4, skip2, skip3, direction, Dif, profitBH, profitSH):
        self.total_trades += 1
        skip4 = 0

        if Dif > SP.iwma_minDif_ratio:
            Dif = Dif * 1.5
        elif Dif < SP.iwma_minDif_ratio:
            Dif = 0
            skip4 = 1
        if Dif > 2:
            Dif = 2

        volume1 = self.balance1 * SP.VolumeBalanceRatio
        volume1 = round(volume1, 2)
        volume2 = self.balance2 * SP.VolumeBalanceRatio
        volume2 = round(volume2, 2)
        volume3 = self.balance3 * SP.VolumeBalanceRatio
        volume3 = round(volume3, 2)
        volume4 = self.balance4 * SP.VolumeBalanceRatio
        volume4 = volume4 * Dif
        volume4 = round(volume4, 2)
        # volume5 = self.balance5 * SP.VolumeBalanceRatio
        # volume5 = round(volume5, 2)
        if volume1 < SP.minLot:
            volume1 = SP.minLot
        if volume2 < SP.minLot:
            volume2 = SP.minLot
        if volume3 < SP.minLot:
            volume3 = SP.minLot
        if volume4 < SP.minLot:
            volume4 = SP.minLot
        # if volume5 < SP.minLot:
        #     volume5 = SP.minLot
        pips1 = profit1*SP.PricePipRatio - SP.spread
        pips2 = profit2*SP.PricePipRatio - SP.spread
        pips3 = profit3*SP.PricePipRatio - SP.spread
        pips4 = profit4*SP.PricePipRatio - SP.spread
        pipsBH = profitBH*SP.PricePipRatio
        pipsSH = profitSH*SP.PricePipRatio
        # pips5 = profit5*SP.PricePipRatio - SP.spread

        self.balance_pips1 += pips1
        self.balance1 += pips1 * volume1 * SP.PricePerLot
        if skip2 == 1:
            self.trades_standby2 += 1
        else:
            self.balance_pips2 += pips2
            self.balance2 += pips2 * volume2 * SP.PricePerLot
        if skip3 == 1:
            self.trades_standby3 += 1
        else:
            self.balance_pips3 += pips3
            self.balance3 += pips3 * volume3 * SP.PricePerLot
        if skip4 == 1:
            self.trades_standby4 += 1
        else:
            self.balance_pips4 += pips4
            self.balance4 += pips4 * volume4 * SP.PricePerLot

        self.balance_pipsBH = pipsBH
        self.balanceBH = SP.InitialBalance + pipsBH * SP.volumeBH * SP.PricePerLot
        self.balance_pipsSH = pipsSH
        self.balanceSH = SP.InitialBalance + pipsSH * SP.volumeBH * SP.PricePerLot

        if direction == 1:
            self.longs1 += 1
            if skip2 != 1:
                self.longs2 += 1
            if skip3 != 1:
                self.longs3 += 1
            if skip4 != 1:
                self.longs4 += 1
        if direction == -1:
            self.shorts1 += 1
            if skip2 != 1:
                self.shorts2 += 1
            if skip3 != 1:
                self.shorts3 += 1
            if skip4 != 1:
                self.shorts4 += 1

        self.Balance1[index] = self.balance1
        self.Balance2[index] = self.balance2
        self.Balance3[index] = self.balance3
        self.Balance4[index] = self.balance4
        self.BalanceBH[index] = self.balanceBH
        self.BalanceSH[index] = self.balanceSH
        # self.BalanceBH_nS[index] = self.balanceBH - (SP.swap * (self.total_trades - 1))
        # self.BalanceSH_nS[index] = self.balanceSH - (SP.swap * (self.total_trades - 1))
        ROI1 = ((self.Balance1[index] - SP.InitialBalance) / SP.InitialBalance) * 100
        ROI2 = ((self.Balance2[index] - SP.InitialBalance) / SP.InitialBalance) * 100
        ROI3 = ((self.Balance3[index] - SP.InitialBalance) / SP.InitialBalance) * 100
        ROI4 = ((self.Balance4[index] - SP.InitialBalance) / SP.InitialBalance) * 100
        ROIBH = ((self.BalanceBH[index] - SP.InitialBalance) / SP.InitialBalance) * 100
        ROISH = ((self.BalanceSH[index] - SP.InitialBalance) / SP.InitialBalance) * 100


        #Set min and max balances
        if ROI1 < self.balance_min1:
            self.balance_min1 = ROI1
        if ROI2 < self.balance_min2:
            self.balance_min2 = ROI2
        if ROI3 < self.balance_min3:
            self.balance_min3 = ROI3
        if ROI4 < self.balance_min4:
            self.balance_min4 = ROI4
        if ROIBH < self.balance_minBH:
            self.balance_minBH = ROIBH
        if ROISH < self.balance_minSH:
            self.balance_minSH = ROISH

        if ROI1 > self.balance_max1:
            self.balance_max1 = ROI1
        if ROI2 > self.balance_max2:
            self.balance_max2 = ROI2
        if ROI3 > self.balance_max3:
            self.balance_max3 = ROI3
        if ROI4 > self.balance_max4:
            self.balance_max4 = ROI4
        if ROIBH > self.balance_maxBH:
            self.balance_maxBH = ROIBH
        if ROISH > self.balance_maxSH:
            self.balance_maxSH = ROISH

        if profit1 > 0:
            self.accurate_trades1 += 1
        if profit2 > 0:
            self.accurate_trades2 += 1
        if profit3 > 0:
            self.accurate_trades3 += 1
        if profit4 > 0 and skip4 != 1:
            self.accurate_trades4 += 1


    def compute_metrics(self, accuracyIWMA):
        self.accuracyIWMA = np.mean(accuracyIWMA)
        self.accuracyTRADE1 = self.accurate_trades1 / self.total_trades
        self.accuracyTRADE2 = self.accurate_trades2 / (self.total_trades - self.trades_standby2)
        self.accuracyTRADE3 = self.accurate_trades3 / (self.total_trades - self.trades_standby3)
        self.accuracyTRADE4 = self.accurate_trades4 / (self.total_trades - self.trades_standby4)
        # self.accuracyTRADE5 = self.accurate_trades5 / (self.total_trades - self.trades_standby5)
    def show_results(self, priceDifTotal):
        print("Accuracy IWMA: %f" % self.accuracyIWMA)
        print("Total Trades: %f" % self.total_trades)
        averagePriceDif = priceDifTotal/self.total_trades
        print("Average Price Difference: %f" % averagePriceDif)
        print("\n")
        print("Total Accurate Trades1: %f" % self.accurate_trades1)
        print("Accuracy 1: %f" % self.accuracyTRADE1)
        print("Maximum ROI1: %f" % self.balance_max1)
        print("Minimum ROI1: %f" % self.balance_min1)
        print("Trades LONG: %f" % self.longs1)
        print("Trades SHORT: %f" % self.shorts1)
        print("Final Balance1: %f" % self.balance1)
        print("\n")
        print("Total Accurate Trades2: %f" % self.accurate_trades2)
        print("Accuracy 2: %f" % self.accuracyTRADE2)
        print("Total Standby Trades2: %d" % self.trades_standby2)
        print("Balance in pips2: %f" % self.balance_pips2)
        print("Maximum ROI2 : %f" % self.balance_max2)
        print("Minimum ROI2 : %f" % self.balance_min2)
        print("Trades LONG: %f" % self.longs2)
        print("Trades SHORT: %f" % self.shorts2)
        print("Final Balance2: %f" % self.balance2)
        print("\n")
        print("Total Accurate Trades3: %f" % self.accurate_trades3)
        print("Accuracy 3: %f" % self.accuracyTRADE3)
        print("Total Standby Trades3: %d" % self.trades_standby3)
        print("Balance in pips3: %f" % self.balance_pips3)
        print("Maximum ROI3: %f" % self.balance_max3)
        print("Minimum ROI3: %f" % self.balance_min3)
        print("Trades LONG: %f" % self.longs3)
        print("Trades SHORT: %f" % self.shorts3)
        print("Final Balance3: %f" % self.balance3)
        print("\n")
        print("Total Accurate Trades4: %f" % self.accurate_trades4)
        print("Accuracy 4: %f" % self.accuracyTRADE4)
        print("Total Standby Trades4: %d" % self.trades_standby4)
        print("Maximum ROI4: %f" % self.balance_max4)
        print("Minimum ROI4: %f" % self.balance_min4)
        print("Trades LONG: %f" % self.longs4)
        print("Trades SHORT: %f" % self.shorts4)
        print("Final Balance4: %f" % self.balance4)
        print("\n")
        print("Balance in pipsBH: %f" % self.balance_pipsBH)
        print("Maximum ROI BH: %f" % self.balance_maxBH)
        print("Minimum ROI BH: %f" % self.balance_minBH)
        print("Final BalanceBH: %f" % self.balanceBH)
        print("\n")
        print("Balance in pipsSH: %f" % self.balance_pipsSH)
        print("Maximum ROI SH (pips): %f" % self.balance_maxSH)
        print("Minimum ROI SH (pips): %f" % self.balance_minSH)
        print("Final BalanceSH: %f" % self.balanceSH)
        # print("\n")
        # print("Total Accurate Trades5: %f" % self.accurate_trades5)
        # print("Accuracy 5: %f" % self.accuracyTRADE5)
        # print("Total Standby Trades5: %d" % self.trades_standby5)
        # print("Balance in pips5: %f" % self.balance_pips5)
        # print("Maximum Balance5 (pips): %f" % self.balance_max5)
        # print("Minimum Balance5 (pips): %f" % self.balance_min5)
        # print("Final Balance5: %f" % self.balance5)


#New simulation
SimTest = Simulation()

#Read Dataframe with training and test values
vector_IWMA = pd.read_csv('Data/EURUSD/Vectors30Min/IWMA_SIDE.csv', index_col=0)
vector_prices = pd.read_csv('Data/EURUSD/Vectors30Min/prices_SIDE.csv', index_col=0)

#Ranges of train and test data
train_range = vector_IWMA.columns.tolist()[:HP.TrainingRange]
test_range = vector_IWMA.columns.tolist()[HP.TrainingRange:]
time_range = vector_IWMA.index.tolist()[0:HP.pos_trainingEnd]

#Full vectors for training and testing
vectorX = vector_IWMA[0:HP.pos_trainingEnd].copy()
vectorY = vector_IWMA[HP.pos_target:].copy()
vectorI = vector_IWMA[HP.pos_trainingEnd-1:HP.pos_trainingEnd].copy()
priceI = vector_prices[HP.pos_trainingEnd-1:HP.pos_trainingEnd].copy()
priceF = vector_prices[HP.pos_target:].copy()

# #Split vectors for training
# vectorX_train = vectorX[train_range].copy().transpose()
# vectorY_train = vectorY[train_range].copy().transpose()
# vectorI_train = vectorI[train_range].copy().transpose()
# priceI_train = priceI[train_range].copy().transpose()
# priceF_train = priceF[train_range].copy().transpose()

#Split vectors for testing
vectorX_test = vectorX[test_range].copy().transpose()
vectorY_test = vectorY[test_range].copy().transpose()
vectorI_test = vectorI[test_range].copy().transpose()
priceI_test = priceI[test_range].copy().transpose()
priceF_test = priceF[test_range].copy().transpose()

#Vectors for predictions and simulation
features = np.array(vectorX_test.values)
featuresLSTM = features.reshape(HP.TestingRange, HP.pos_trainingEnd, 1)
target = np.array(vectorY_test.values.tolist())
target = np.concatenate(target).ravel()
initial = np.array(vectorI_test.values.tolist())
initial = np.concatenate(initial).ravel()
price1 = np.array(priceI_test.values.tolist())
price1 = np.concatenate(price1).ravel()
price2 = np.array(priceF_test.values.tolist())
price2 = np.concatenate(price2).ravel()

#Accuracy vectors, save 1 or 0 for trade
accuracyIWMA = np.empty([len(target)])

#Define custom objects and load previsously trained model
custom_objects = {'opt': HP.opt, 'sum_squared_error': HP.sum_squared_error, 'root_mean_squared_error': HP.root_mean_squared_error}
ANNmodel = tf.keras.models.load_model('Models/ANNmodel_SIDE', custom_objects=custom_objects)
print("Model loaded successfully")

#Save model prediction based on features
prediction = ANNmodel.predict(features).reshape(-1, )

##############################
#LOOP TO ITERATE OVER EACH DAY
##############################
priceDifTotal = 0
for index, value in enumerate(initial):
    skip2 = 0
    skip3 = 0
    direction = 0
    priceDifTotal = priceDifTotal + abs(price2[index] - price1[index])

    #Accuracy IWMA
    if target[index] > value and prediction[index] > value:
        accuracyIWMA[index] = 1
    elif target[index] < value and prediction[index] < value:
        accuracyIWMA[index] = 1
    else:
        accuracyIWMA[index] = 0

    #Profit calculation
    if prediction[index] > value:
        direction = 1
        profit1 = price2[index] - price1[index]
        profit4 = price2[index] - price1[index]
        Dif = prediction[index] - value
        Dif = Dif / abs(value)
        if prediction[index] > 0:
            profit2 = price2[index] - price1[index]
            profit3 = price2[index] - price1[index]
        else:
            minDif = abs(value) * SP.iwma_minDif_ratio
            if (prediction[index] - value) > minDif:
                profit3 = price2[index] - price1[index]
            else:
                profit3 = 0
                skip3 = 1
            profit2 = 0
            skip2 = 1
    elif prediction[index] < value:
        direction = -1
        profit1 = price1[index] - price2[index]
        profit4 = price1[index] - price2[index]
        Dif = value - prediction[index]
        Dif = Dif / abs(value)
        if prediction[index] < 0:
            profit2 = price1[index] - price2[index]
            profit3 = price1[index] - price2[index]
        else:
            minDif = abs(value) * SP.iwma_minDif_ratio
            if (value - prediction[index]) > minDif:
                profit3 = price1[index] - price2[index]
            else:
                profit3 = 0
                skip3 = 1
            profit2 = 0
            skip2 = 1
    else:
        profit1 = 0
        profit2 = 0
        profit3 = 0
        profit4 = 0
    profitBH = price2[index] - SP.FirstPrice
    profitSH = SP.FirstPrice - price2[index]
    SimTest.new_trade(index, profit1, profit2, profit3, profit4, skip2, skip3, direction, Dif, profitBH, profitSH)

SimTest.compute_metrics(accuracyIWMA)
SimTest.show_results(priceDifTotal)

import plotly
import plotly.graph_objs as go
from plotly.offline import iplot
plotly.offline.init_notebook_mode()

############
#RANDOM WALK
############
#np.random.seed(1234)

steps = np.random.normal(loc=0, scale=0.0001, size=260)
random_walk = steps

from simulator_12 import SimTest as ST12


traceP = go.Scatter(x=vectorY_test.index,y=prediction,name = 'Prediction', line=dict(color='#636EFA'))
traceT = go.Scatter(x=vectorY_test.index,y=target,name = 'Target', line=dict(color='#EF553B'))
trace3 = go.Scatter(x=vectorY_test.index,y=initial, name = 'Price at Decision')
traceRW = go.Scatter(x=vectorY_test.index, y=random_walk, name = 'Monte Carlo', line=dict(color='#636EFA'))
trace4 = go.Scatter(x=vectorY_test.index,y=price1, name = 'Price at 12:00')
trace5 = go.Scatter(x=vectorY_test.index,y=price2, name = 'Price at 16:30')

strategyS = go.Scatter(x=vectorY_test.index,y=((ST12.Balance1-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Single ANN', line=dict(color='#FF6692'))
strategyM = go.Scatter(x=vectorY_test.index,y=((SimTest.Balance1-SP.InitialBalance)/SP.InitialBalance)*100, name = 'SVM System', line=dict(color='#B6E880'))

strategy1 = go.Scatter(x=vectorY_test.index,y=((SimTest.Balance1-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Strategy A')
strategy2 = go.Scatter(x=vectorY_test.index,y=((SimTest.Balance2-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Strategy B')
strategy3 = go.Scatter(x=vectorY_test.index,y=((SimTest.Balance3-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Strategy C')
strategy4 = go.Scatter(x=vectorY_test.index,y=((SimTest.Balance4-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Strategy D', line=dict(color='#AB63FA'))
strategyBH = go.Scatter(x=vectorY_test.index,y=((SimTest.BalanceBH-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Strategy B&H', line=dict(color='#FFA15A'))
strategySH = go.Scatter(x=vectorY_test.index,y=((SimTest.BalanceSH-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Strategy S&H', line=dict(color='#19D3F3'))
# strategyBH_nS = go.Scatter(x=vectorY_test.index,y=((SimTest.BalanceBH_nS-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Strategy B&H', line=dict(color='#FF6692'))
# strategySH_nS = go.Scatter(x=vectorY_test.index,y=((SimTest.BalanceSH_nS-SP.InitialBalance)/SP.InitialBalance)*100, name = 'Strategy S&H', line=dict(color='#B6E880'))
# strategy5 = go.Scatter(x=vectorY_test.index,y=SimTest.Balance5, name = 'Strategy 5')

layout1 = go.Layout(
    # title='Balance over time (10K initial)',
    xaxis=dict(title='Time'),
    yaxis=dict(title='ROI[%]', ticksuffix="%"),
    legend = dict(orientation = 'h', xanchor = "center",x = 0.5,y= 1.2)
)
layout11 = go.Layout(
    # title='Balance over time (10K initial)',
    xaxis=dict(title='Time'),
    yaxis=dict(title='ROI[%]', ticksuffix="%"),
    legend=dict(orientation='h', xanchor="center", x=0.5, y=1.1)
)
layout2 = go.Layout(
    #title='EURUSD',
    xaxis=dict(title='Time'),
    yaxis=dict(title='IWMA')
)
layout3 = go.Layout(
    title='EURUSD',
    xaxis=dict(title='Time'),
    yaxis=dict(title='Price')
)

fig9 = dict(data=[strategyS, strategyM], layout=layout11)
iplot(fig9)
fig1 = dict(data=[strategy1, strategy2, strategy3, strategy4], layout=layout1)
fig4 = dict(data=[strategy4, strategyBH, strategySH], layout=layout1)
fig5 = dict(data=[strategy1, strategy2, strategy3, strategy4, strategyBH, strategySH], layout=layout1)
fig2 = dict(data=[traceP, traceT, trace3], layout=layout2)
fig22 = dict(data=[traceT, traceP], layout=layout2)
fig21 = dict(data=[traceT, traceRW], layout=layout2)
fig3 = dict(data=[trace4, trace5], layout=layout3)
iplot(fig1)
iplot(fig4)
iplot(fig2)
iplot(fig22)
iplot(fig21)
iplot(fig3)
iplot(fig5)
