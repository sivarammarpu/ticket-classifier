# Front Desk: service desk ticket classification with deep learning

Reads a support ticket and picks the team. Sends the sure ones by itself and leaves the rest for a person.

**Live app: https://sivaram-ticket-desk.streamlit.app**

![Screenshot](docs/screenshot.png)

## Results

Real tickets from an IT support company, mostly in English, Spanish, Portuguese and German, in 7 classes. 1,572 for training, and 532 for testing after removing 125 test tickets that were word for word in the training set.

| Model | Right | Macro F1 |
|---|---|---|
| **Language model + CNN (PyTorch)** | **81.0%** | **0.78** |
| TF-IDF + logistic regression | 78.4% | 0.75 |

In five-fold tests on the training tickets the order was the same: 84.4% against 82.3%.

The useful number is this one: at its default setting the app sends **69% of tickets by itself and is right on 92% of them**.

## How it works

1. `multilingual-e5-small`, a frozen language model, turns each word piece into 384 numbers. That is how 1,572 tickets can be enough for several languages.
2. A text CNN in PyTorch looks at windows of 1 to 4 pieces, keeps the strongest signal of each filter and picks one of seven desks. Four networks with different starting weights are averaged.
3. The network is exported to ONNX, so the app needs no PyTorch and runs on a small CPU.
4. The line for "send by itself" was set on training tickets that were held back, not on the test.
5. Marked words: each part of the ticket is taken out in turn to see how much less sure the model becomes.

## Run it

```bash
git clone https://github.com/sivarammarpu/ticket-classifier
cd ticket-classifier
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Train again with `pip install -r requirements-train.txt` and `python train.py` (about 10 minutes on two CPU cores). `python -m pytest` runs the tests.

## Limits

- The desks are those of one company. Another company needs its own labelled tickets and a new training run.
- Accounts and General support overlap in the original labels, and that is where most mistakes are.
- It reads Telugu and Hindi tickets too, but that has not been measured.

Built by [Sivaram Marpu](https://github.com/sivarammarpu). The idea comes from the DataCamp project "Service Desk Ticket Classification with Deep Learning"; the data, code and app are different. Data: [Classification of IT Support Tickets](https://doi.org/10.5281/zenodo.7648117), Leonardo Santiago Benitez Pereira, CC BY 4.0.
