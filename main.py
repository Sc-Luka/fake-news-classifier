import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

device = "cuda" if torch.cuda.is_available() else "cpu"

fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

fake['label'] = 0  # 0 for fake
real['label'] = 1  # 1 for real

data = pd.concat([fake, real], ignore_index=True)

print(data)

vectorizer = CountVectorizer(stop_words='english', max_features=5000)
X = vectorizer.fit_transform(data['text']).toarray()
y = data['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32, device=device)
y_train = torch.tensor(y_train, dtype=torch.long, device=device)

X_test = torch.tensor(X_test, dtype=torch.float32, device=device)
y_test = torch.tensor(y_test, dtype=torch.long, device=device)


class NewsClassifier(nn.Module):
    def __init__(self, input_size):
        super(NewsClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)
        self.dropout = nn.Dropout(0.5)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.gelu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


model = NewsClassifier(input_size=X_train.shape[1]).to(device)
print(model)

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

model.train()

for epochs in range(100):

    pred = model(X_train)

    loss = loss_fn(pred, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epochs % 10 == 0:
        print(f"Epoch: {epochs}, Loss: {loss.item():.4f}")


torch.save(model.state_dict(), 'model.pth')

test_model = NewsClassifier(input_size=X_train.shape[1]).to(device)
test_model.load_state_dict(torch.load("model.pth"))

test_model.eval()

with torch.inference_mode():
    test_pred = test_model(X_test)
    test_loss = loss_fn(test_pred, y_test)

predicted_classes = torch.argmax(test_pred, dim=1)
accuracy = (predicted_classes == y_test).float().mean()

print(f"Test Loss: {test_loss.item():.4f}")
print(f"Test Accuracy: {accuracy.item():.4f}")
