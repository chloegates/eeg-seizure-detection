import mne
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier #Train AI model

#Load EEG data
file_path = '/Users/chloegates/EEG Scans/S001/S001R03.edf'
raw = mne.io.read_raw_edf(file_path, preload=True)

data = raw.get_data()


#Break into smalltime windows

sfreq = raw.info["sfreq"] #EEG device records 160 data points per second per channel
window_size = int(2 * sfreq)
#2 seconds, long enough to contain meaningful patterns
#short enough to train an AI model on many samples

#Break into smalltime windows
windows = []
for start in range(0, data.shape[1] - window_size, window_size):
    window = data[:, start:start + window_size]
    windows.append(window)
#data.shape[1] - This is the total number of time samples (columns) in your EEG data
#window_size - How many samples you want per chunk/ Example (2 seconds at 160 Hz) *320 samples
#(0, total video length - 320, 320)
# 0 -> 320
#320 -> 640
#640 -> 960


#Extract features (AI learns this part)
features = []
for window in windows:
    feat = []
    for channel in window:
        feat.append(np.mean(channel))   #average signal
        feat.append(np.std(channel))    #standard deviation: variability
        feat.append(np.max(channel))    #peaks
        feat.append(np.min(channel))    #minimum
    features.append(feat)

X_features = np.array(features)


#Create labels (for now we simulate)
y = np.zeros(len(X_features)) #preetned class 0 = one state

#Train AI model

#Split
X_train, X_test, y_train, y_test = train_test_split(

    X_features, y,

    test_size=0.2,

    random_state=42,

    shuffle=True

)

#Train
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)


# #Test model
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

#Using fake.sane labels
#1.0 -> 100% accuracy
# This usually happens when:

# * all labels are the same (e.g., all 0s)
# * train/test data is accidentally identical
# * features directly encode the answer (data leakage)



#Realistic EEG classification:
#Simple ML (basic features) 60–85%
#Good feature engineering   70–90%
#Deep learning EEG          80–95%
#100% accuracy              suspicious
