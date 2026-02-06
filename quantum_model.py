import streamlit as st
import pandas as pd
import numpy as np
from math import sqrt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error

from qiskit.circuit import QuantumCircuit, Parameter
from qiskit.circuit.library import n_local
from qiskit_aer.primitives import Sampler
from qiskit_machine_learning.neural_networks import SamplerQNN
from qiskit_machine_learning.algorithms import NeuralNetworkClassifier
from qiskit_algorithms.optimizers import COBYLA

st.set_page_config(
    page_title="Quantum vs Classical AI",
    layout="wide",
    initial_sidebar_state="collapsed"
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

html, body, .stApp {
    background: radial-gradient(circle at top left, #0f2027, #203a43, #2c5364);
    font-family: 'Inter', sans-serif;
    color: #f5f5f5;
}

.glass {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(12px);
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 22px;
    border: 1px solid rgba(255,255,255,0.08);
}

h1, h2, h3 {
    color: #ffd166;
}

.stButton>button {
    background: linear-gradient(135deg, #ffd166, #f4a261);
    color: #111;
    border-radius: 12px;
    font-weight: 600;
}

.stMetric {
    background: rgba(255,255,255,0.05);
    border-radius: 14px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)


st.title(" Quantum vs Classical AI Dashboard")
st.caption("Hybrid ML system with real quantum circuits (simulated)")


uploaded_file = st.file_uploader(" Upload CSV Dataset", type=["csv"])

if not uploaded_file:
    st.info("Upload a CSV file to begin.")
    st.stop()


df = pd.read_csv(uploaded_file)
df.columns = df.columns.str.strip()

st.markdown('<div class="glass"><h3>Dataset Preview</h3></div>', unsafe_allow_html=True)
st.dataframe(df.head())


possible_targets = [
    c for c in df.columns
    if c.lower() in ["target", "label", "outcome", "survived"]
    or df[c].nunique() <= 10
]

target = possible_targets[0] if possible_targets else df.columns[-1]


features = [
    c for c in df.columns
    if c != target
    and c.lower() not in ["id", "passengerid"]
    and np.issubdtype(df[c].dtype, np.number)
]

st.markdown(
    f"<div class='glass'> Target: <b>{target}</b><br>Features: {features}</div>",
    unsafe_allow_html=True
)

if len(features) == 0:
    st.error("No numeric features found.")
    st.stop()

X = df[features].values
y = df[target].values

mask = ~np.isnan(X).any(axis=1)
X, y = X[mask], y[mask]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


if np.issubdtype(y.dtype, np.floating) and len(np.unique(y)) > 10:
    task_type = "regression"
else:
    task_type = "classification"

st.markdown(f"<div class='glass'> Task Type: <b>{task_type.upper()}</b></div>",
            unsafe_allow_html=True)

#this is classical model section
st.markdown('<div class="glass"><h3>Classical Model</h3></div>',
            unsafe_allow_html=True)

comparison = {}

if task_type == "classification":
    if len(np.unique(y_train)) < 2:
        st.error("Only one class present. Classification impossible.")
        st.stop()

    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    classical_score = accuracy_score(y_test, y_pred)
    st.metric("Accuracy", f"{classical_score*100:.2f}%")
    comparison["Classical ML"] = classical_score

else:
    reg = LinearRegression()
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    rmse = sqrt(mean_squared_error(y_test, y_pred))
    st.metric("RMSE", f"{rmse:.3f}")
    comparison["Classical ML"] = rmse


if task_type == "classification":

    st.markdown('<div class="glass"><h3>Quantum VQC</h3></div>',
                unsafe_allow_html=True)

    subset = min(40, len(X_train))
    Xq = X_train[:subset]
    yq = y_train[:subset]
#this is quantum model section, we are using variational quantum circuit (VQC) for classification task, we are using qiskit library to build the quantum circuit and train the model, we are using COBYLA optimizer for training the model, we are using accuracy score to evaluate the model performance
    qubits = min(4, Xq.shape[1])
    Xq = Xq[:, :qubits]
    Xt = X_test[:, :qubits]

    params = [Parameter(f"x{i}") for i in range(qubits)]

    feature_map = QuantumCircuit(qubits)
    for i in range(qubits):
        feature_map.ry(params[i], i)

    ansatz = n_local(
        num_qubits=qubits,
        rotation_blocks=["ry", "rz"],
        entanglement_blocks="cz",
        reps=1
    )

    qc = feature_map.compose(ansatz)

    qnn = SamplerQNN(
        circuit=qc,
        input_params=params,
        weight_params=ansatz.parameters,
        interpret=lambda x: x % 2,
        output_shape=2
    )

    optimizer = COBYLA(maxiter=10)
    q_clf = NeuralNetworkClassifier(qnn, optimizer=optimizer)

    q_clf.fit(Xq, yq)
    yq_pred = q_clf.predict(Xt)

    quantum_score = accuracy_score(y_test, yq_pred)
    st.metric("Quantum Accuracy", f"{quantum_score*100:.2f}%")

    comparison["Quantum VQC"] = quantum_score


st.markdown('<div class="glass"><h3> Model Comparison</h3></div>',
            unsafe_allow_html=True)

df_cmp = pd.DataFrame.from_dict(
    comparison, orient="index", columns=["Score"]
)

st.bar_chart(df_cmp)


