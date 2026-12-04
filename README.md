//C++ point transform from sensor position to world position
// 3D point cloud rigid-body transform from sensor frame to world frame (C++17)
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

struct P3 {
    double x;
    double y;
    double z;
};

using M3 = std::array<std::array<double, 3>, 3>;

// Check that all coordinates of a 3D point are finite.
bool isFinitePoint(const P3& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

// Check that all entries of a 3x3 matrix are finite.
bool isFiniteMatrix(const M3& R) {
    for (const auto& row : R) {
        for (double v : row) {
            if (!std::isfinite(v)) return false;
        }
    }
    return true;
}

// Single-point rigid transform: q = R * p + t
P3 transformPoint(const P3& p, const M3& R, const P3& t) {
    return {
        R[0][0] * p.x + R[0][1] * p.y + R[0][2] * p.z + t.x,
        R[1][0] * p.x + R[1][1] * p.y + R[1][2] * p.z + t.y,
        R[2][0] * p.x + R[2][1] * p.y + R[2][2] * p.z + t.z
    };
}

// Filter invalid / out-of-range sensor points and transform to world frame.
std::vector<P3> transformCloud(
    const std::vector<P3>& cloud,
    const M3& R,
    const P3& t,
    double maxSensorRange) {
    if (!std::isfinite(maxSensorRange) || maxSensorRange <= 0.0) {
        throw std::invalid_argument("maxSensorRange must be finite and positive");
    }
    if (!isFiniteMatrix(R) || !isFinitePoint(t)) {
        throw std::invalid_argument("Transform R and t must contain only finite values");
    }

    std::vector<P3> out;
    out.reserve(cloud.size());

    for (const auto& p : cloud) {
        if (!isFinitePoint(p) || std::hypot(p.x, p.y, p.z) > maxSensorRange) {
            continue;
        }
        P3 q = transformPoint(p, R, t);
        if (isFinitePoint(q)) {
            out.push_back(q);
        }
    }
    return out;
}

int main() {
    const M3 R{{
        {{0.0, -1.0, 0.0}},
        {{1.0,  0.0, 0.0}},
        {{0.0,  0.0, 1.0}}
    }};
    const P3 t{1.0, 2.0, 3.0};

    const std::vector<P3> cloud{
        {1.0, 0.0, 0.0},  // range 1.0 -> kept -> (1, 3, 3)
        {3.0, 0.0, 0.0},  // range 3.0 -> filtered out
        {0.0, 2.0, 0.0}   // range 2.0 -> kept -> (-1, 2, 3)
    };

    const std::vector<P3> result = transformCloud(cloud, R, t, 2.0);
    for (const P3& point : result) {
        std::cout << point.x << ' ' << point.y << ' ' << point.z << '\n';
    }
    return 0;
}


# transformer-PyTorch-pipeline
#This project was implemented manually as a learning exercise to understand the full machine learning pipeline and the internal structure of a simple Transformer model. The code was written step by step rather than generated as a complete end-to-end solution.

import torch 
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader 
import pandas as pd
import numpy as np

#1.import data
df = pd.read_csv("sample_DataBase.csv") 

#2. data cleaning: no target. If features is None could be filled by train mean
target_column = "target"
if target_column not in df.columns:
    raise ValueError("target column does not exist")
df = df.dropna(subset = [target_column])
df = df.drop_duplicates()
print(df.isna().sum())
n = len(df)
m = len(df.columns)

#3. data split
train_size = int(0.7 * n)
val_size = int(0.15 * n)
test_size = n - train_size - val_size

df = df.sample(frac = 1, random_state = 42).reset_index(drop = True)
train_set = df.iloc[:train_size].copy()
val_set = df.iloc[train_size:train_size + val_size].copy()
test_set = df.iloc[train_size + val_size:].copy()
print("Train:", len(train_set))
print("Validation:", len(val_set))
print("Test", (test_set))

X_train = train_set.drop(columns = [target_column]).copy()
y_train = train_set[target_column].copy()

X_val = val_set.drop(columns=[target_column]).copy()
y_val = val_set[target_column].copy()

X_test = test_set.drop(columns=[target_column]).copy()
y_test = test_set[target_column].copy()


#4.data preprocessing
feature_means = {}
for column in X_train.columns:
    total = 0
    count = 0
    for x in X_train[column]:
        if not pd.isna(x):
            total += x
            count += 1
    feature_means[column] = total / count

for column in X_train.columns:
    X_train[column] = X_train[column].fillna(feature_means[column])

for column in X_val.columns:
    X_val[column] = X_val[column].fillna(feature_means[column])

for column in X_test.columns:
    X_test[column] = X_test[column].fillna(feature_means[column])

feature_std = {}
for column in X_train.columns:
    mean = feature_means[column]
    squared_sum = 0
    count = 0
    for x in X_train[column]:
        squared_sum += (x - mean) ** 2
        count += 1
    variance = squared_sum / count
    std = variance ** 0.5
    feature_std[column] = std

for column in X_train.columns:
    mean = feature_means[column]
    std = feature_std[column]

    X_train[column] = (X_train[column] - mean) / std
    X_val[column] = (X_val[column] - mean) / std
    X_test[column]  = (X_test[column] - mean) / std

#5. model set up and dataloader
X_train_tensor = torch.tensor(X_train.to_numpy(), dtype = torch.float32)
X_val_tensor = torch.tensor(X_val.to_numpy(), dtype = torch.float32)
X_test_tensor = torch.tensor(X_test.to_numpy(), dtype = torch.float32)
y_train_tensor = torch.tensor(y_train.to_numpy(), dtype = torch.long)
y_val_tensor = torch.tensor(y_val.to_numpy(), dtype = torch.long)
y_test_tensor = torch.tensor(y_test.to_numpy(), dtype = torch.long)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size,shuffle=False)

class SimpleTransformer(nn.Module):
    def __init__(self, d_model = 128, nhead = 4, num_layer = 2, num_classes = 2):
        super().__init__()
        self.input_linear = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model = d_model, nhead = nhead, batch_first = True)
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers = num_layer)
        self.fc = nn.Linear(d_model, num_classes)
    
    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.input_linear(x)
        x = self.transformer(x)
        x = x.mean(dim = 1)
        x = self.fc(x)
        return x

model = SimpleTransformer(d_model = 128, nhead = 4, num_layer = 2, num_classes =2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

#6. loop for training and val
epochs = 20
for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += (loss.item())
        prediction = output.argmax(dim = 1)
        train_correct += (prediction == y_batch).sum().item()
        train_total += (y_batch.size(0))
    
    train_accuracy = (train_correct / train_total)

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            output = model(X_batch)
            loss = criterion(output, y_batch)
            val_loss += (loss.item())
            prediction = output.argmax(dim = 1)
            val_correct += (prediction = y_batch).sum().item()
            val_total += (y_batch.size(0))
    val_accuracy = (val_correct / val_total)
    print(f"Epoch {...}")

#7. test
model.eval()
test_loss = 0.0
test_correct = 0
test_total = 0

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        output = model(X_batch)
        loss = criterion(output, y_batch)
        test_loss += (loss.item())

        prediction = output.argmax(dim = 1)
        test_correct += (prediction == y_batch).sum().item()

        test_total += (y_batch.size(0))
test_accuracy = (test_correct / test_total)
print("Test Loss:", test_loss / len(test_loader))
print("Test Accuracy:", test_accuracy)
