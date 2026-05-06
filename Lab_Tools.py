import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans

# STEP 1: LOAD & EXPLORE
df = pd.read_csv("Mall_Customers.csv")

print("=" * 40)
print("STEP 1: LOADING MALL DATASET")
print("=" * 40)
print(df.head())
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Dtypes:\n", df.dtypes)

# STEP 2: MISSING & DUPLICATES
print("\nSTEP 2: MISSING & DUPLICATES")
print("Missing:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

# STEP 3: DISTRIBUTIONS (histograms)
print("\nSTEP 3: DISTRIBUTIONS")
num_cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']

for col in num_cols:
    plt.figure(figsize=(7,4))
    plt.hist(df[col], bins=20, color='steelblue', edgecolor='black')
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()
    print(f"{col} → Skewness: {df[col].skew():.3f}")

# STEP 4: RELATIONSHIPS (heatmap + pairplot)
print("\nSTEP 4: RELATIONSHIPS")
plt.figure(figsize=(8,6))
sns.heatmap(df[num_cols].corr(), annot=True,
            cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.show()

# STEP 5: GENDER COMPARISON
print("\nSTEP 5: GENDER COMPARISON")
print(df.groupby('Gender')[num_cols].mean())

plt.figure(figsize=(8,5))
sns.boxplot(x='Gender', y='Spending Score (1-100)', data=df)
plt.title("Spending Score by Gender")
plt.show()

# STEP 6: OUTLIERS (boxplot)
print("\nSTEP 6: OUTLIERS")
for col in num_cols:
    plt.figure(figsize=(7,3))
    sns.boxplot(x=df[col], color='orange')
    plt.title(f"Outliers in {col}")
    plt.show()

# STEP 7: HANDLE MISSING (already done above)

# STEP 8: ENCODE GENDER
print("\nSTEP 8: ENCODING")
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
# Male=1, Female=0
print("Gender encoded ✅")

# STEP 9: NORMALIZE
print("\nSTEP 9: NORMALIZING")
scaler = StandardScaler()
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
X_scaled = scaler.fit_transform(X)
print("Scaling done ✅")

# STEP 10: ELBOW METHOD (find best K)
print("\nSTEP 10: ELBOW GRAPH")
inertia = []
K_range = range(1, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K_range, inertia, 'bo-', linewidth=2)
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method — Find Best K")
plt.xticks(K_range)
plt.grid(True)
plt.show()
print("Look for the 'elbow' bend — that's your best K!")

# STEP 11: TRAIN KMEANS (best K=5)
print("\nSTEP 11: KMEANS TRAINING")
km = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = km.fit_predict(X_scaled)
print("Clusters assigned ✅")
print(df['Cluster'].value_counts())

# STEP 12: TWEAK PARAMETERS
print("\nSTEP 12: TWEAKING K")
for k in [3, 4, 5, 6]:
    km2 = KMeans(n_clusters=k, random_state=42, n_init=10)
    km2.fit(X_scaled)
    print(f"K={k} → Inertia: {km2.inertia_:.2f}")

# VISUALIZE CLUSTERS
plt.figure(figsize=(8,6))
plt.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    c=df['Cluster'], cmap='viridis', s=50
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.title("Customer Segments (KMeans)")
plt.colorbar(label="Cluster")
plt.show()

# LOADING
df = pd.read_csv("file.csv")
df = pd.read_csv("file.csv", sep=';')    # if semicolon separated

# FIRST LOOK
df.head()                                 # first 5 rows
df.tail()                                 # last 5 rows
df.shape                                  # (rows, cols)
df.columns                                # column names
df.dtypes                                 # data types
df.info()                                 # full summary
df.describe()                             # stats (mean,min,max,std)

# MISSING VALUES
df.isnull().sum()                         # count missing
df.isnull().sum() / len(df)              # % missing
df['col'].fillna(df['col'].mean())        # fill with mean
df['col'].fillna(df['col'].median())      # fill with median
df['col'].fillna(df['col'].mode()[0])     # fill with mode
df.dropna(inplace=True)                   # drop missing rows

# DUPLICATES
df.duplicated().sum()                     # count duplicates
df.drop_duplicates(inplace=True)          # remove duplicates

# VALUE COUNTS
df['col'].value_counts()                  # count each category
df['col'].value_counts(normalize=True)    # percentage
df['col'].nunique()                       # number of unique values
df['col'].unique()                        # what are unique values

# GROUPBY
df.groupby('col')['col2'].mean()          # mean per group
df.groupby('col')['col2'].mean().sort_values(ascending=False)

# CROSSTAB
pd.crosstab(df['col1'], df['col2'])       # frequency table
pd.crosstab(df['col1'], df['col2'], margins=True)

# SKEWNESS & STATS
df['col'].skew()                          # skewness
df['col'].mean()                          # mean
df['col'].median()                        # median
df['col'].std()                           # standard deviation

# ENCODING
le = LabelEncoder()
df['col'] = le.fit_transform(df['col'])   # text → numbers
df = pd.get_dummies(df, columns=['col'])  # one hot encoding

# SCALING
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)        # normalize

# SPLITTING
X = df.drop('target', axis=1)             # features
y = df['target']                          # label
X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# PLOTS
plt.hist(df['col'], bins=30)              # histogram
sns.boxplot(x=df['col'])                  # boxplot (outliers)
sns.countplot(x='col', data=df)           # bar chart
sns.heatmap(df.corr(), annot=True)        # correlation heatmap
plt.scatter(df['col1'], df['col2'])        # scatter plot
sns.pairplot(df, hue='target')            # all vs all
df['col'].value_counts().plot.pie(autopct='%1.1f%%')  # pie chart
sns.boxplot(x='cat_col', y='num_col', data=df)        # boxplot by category


import matplotlib.pyplot as plt
import seaborn as sns

# MATPLOTLIB PLOTS

# 1. HISTOGRAM — distribution of one column
plt.hist(df['col'], bins=30, color='blue', edgecolor='black')
plt.title("Title")
plt.xlabel("X label")
plt.ylabel("Frequency")
plt.show()

# 2. SCATTER PLOT — relationship between 2 columns
plt.scatter(df['col1'], df['col2'], color='red', alpha=0.5)
plt.title("Title")
plt.xlabel("col1")
plt.ylabel("col2")
plt.show()

# 3. LINE PLOT — trends over time
plt.plot(df['col1'], df['col2'], color='green', linewidth=2)
plt.title("Title")
plt.show()

# 4. BAR CHART — category comparison
plt.bar(df['col'].value_counts().index, df['col'].value_counts().values)
plt.title("Title")
plt.show()

# 5. PIE CHART — category percentages
df['col'].value_counts().plot.pie(autopct='%1.1f%%', figsize=(7,7))
plt.title("Title")
plt.show()

# 6. ELBOW GRAPH — for KMeans best K
inertia = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)
plt.plot(range(1, 11), inertia, 'bo-', linewidth=2)
plt.xlabel("K (clusters)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.grid(True)
plt.show()

# 7. CLUSTER SCATTER — visualize KMeans clusters
plt.scatter(df['col1'], df['col2'], c=df['Cluster'], cmap='viridis', s=50)
plt.xlabel("col1")
plt.ylabel("col2")
plt.title("Clusters")
plt.colorbar(label="Cluster")
plt.show()

# SEABORN PLOTS

# 8. BOXPLOT — outliers in one column
sns.boxplot(x=df['col'])
plt.title("Boxplot")
plt.show()

# 9. BOXPLOT by CATEGORY — compare groups
sns.boxplot(x='cat_col', y='num_col', data=df)
plt.title("Boxplot by Category")
plt.show()

# 10. COUNTPLOT — bar chart for categories
sns.countplot(x='col', data=df)
plt.title("Countplot")
plt.show()

# 11. HEATMAP — correlation between all columns
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.show()

# 12. PAIRPLOT — all columns vs all columns
sns.pairplot(df, hue='target_col')
plt.show()

# 13. DISTPLOT/HISTPLOT — distribution with curve
sns.histplot(df['col'], kde=True, color='blue')
plt.title("Distribution")
plt.show()

# 14. VIOLINPLOT — distribution + boxplot combined
sns.violinplot(x='cat_col', y='num_col', data=df)
plt.title("Violin Plot")
plt.show()

# 15. BARPLOT — mean of num column per category
sns.barplot(x='cat_col', y='num_col', data=df)
plt.title("Bar Plot")
plt.show()

from ortools.sat.python import cp_model

model = cp_model.CpModel()

# VARIABLES
x = model.new_int_var(0, 10, "x")          # single variable
queens = [model.new_int_var(0, n-1, f"x_{i}") for i in range(n)]  # list

# CONSTRAINTS
model.add(x != y)                           # not equal
model.add(x == 0)                           # equal
model.add_all_different(queens)             # all different

# CONDITIONAL (if-then)
b = model.new_bool_var("b")
model.add(x == 0).only_enforce_if(b)        # if b → x==0
model.add(x != 0).only_enforce_if(b.Not()) # if not b → x!=0

# SOLVE
solver = cp_model.CpSolver()
status = solver.solve(model)

if status == cp_model.FEASIBLE or status == cp_model.OPTIMAL:
    print(solver.value(x))                  # get value

# PRINT ALL SOLUTIONS (callback)
class SolutionPrinter(cp_model.CpSolverSolutionCallback):
    def __init__(self, vars):
        cp_model.CpSolverSolutionCallback.__init__(self)
        self.vars = vars
        self.count = 0
    def on_solution_callback(self):
        self.count += 1
        print([self.value(v) for v in self.vars])

solver.parameters.enumerate_all_solutions = True
printer = SolutionPrinter(queens)
solver.solve(model, printer)

import math

# NODE CLASS
class Node:
    def __init__(self, value=None):
        self.value = value
        self.children = []

# BUILD TREE FROM NESTED LIST
def build_tree(data):
    node = Node()
    if isinstance(data, list):
        for child in data:
            node.children.append(build_tree(child))
    else:
        node.value = data       # leaf node
    return node

# MINIMAX (no pruning)
def minimax(node, maximizing):
    if not node.children:       # leaf
        return node.value
    if maximizing:
        val = -math.inf
        for child in node.children:
            val = max(val, minimax(child, False))
        return val
    else:
        val = math.inf
        for child in node.children:
            val = min(val, minimax(child, True))
        return val

# ALPHA-BETA PRUNING
def alpha_beta(node, alpha, beta, maximizing):
    if not node.children:       # leaf
        return node.value
    if maximizing:
        val = -math.inf
        for child in node.children:
            val = max(val, alpha_beta(child, alpha, beta, False))
            alpha = max(alpha, val)
            if beta <= alpha:   # PRUNE
                print(f"Pruned: {child.value}")
                break
        return val
    else:
        val = math.inf
        for child in node.children:
            val = min(val, alpha_beta(child, alpha, beta, True))
            beta = min(beta, val)
            if beta <= alpha:   # PRUNE
                print(f"Pruned: {child.value}")
                break
        return val

# RUN
tree_data = [[[8,4],[3,7]],[[6,5],[2,9]]]
root = build_tree(tree_data)

mm_result = minimax(root, True)
print(f"Minimax result: {mm_result}")

ab_result = alpha_beta(root, -math.inf, math.inf, True)
print(f"Alpha-Beta result: {ab_result}")

import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# HMM
states = ["Sunny", "Cloudy", "Rainy"]
state_index = {"Sunny":0, "Cloudy":1, "Rainy":2}

transition_matrix = np.array([
    [0.6, 0.3, 0.1],   # Sunny  → S,C,R
    [0.3, 0.4, 0.3],   # Cloudy → S,C,R
    [0.2, 0.3, 0.5]    # Rainy  → S,C,R
])

def simulate(initial, days):
    current = initial
    seq = [current]
    for _ in range(days-1):
        idx = state_index[current]
        probs = transition_matrix[idx]
        current = np.random.choice(states, p=probs)
        seq.append(current)
    return seq

seq = simulate("Sunny", 10)
print("HMM sequence:", seq)

# Monte Carlo
count = sum(1 for _ in range(10000)
            if simulate("Sunny",10).count("Rainy") >= 3)
print(f"P(>=3 rainy) = {count/10000:.4f}")


# BAYESIAN NETWORK
# STEP 1: Structure
model = DiscreteBayesianNetwork([
    ('Burglary',   'Alarm'),
    ('Earthquake', 'Alarm'),
    ('Alarm', 'JohnCalls'),
    ('Alarm', 'MaryCalls')
])

# STEP 2: CPDs (root nodes = no parents)
cpd_b = TabularCPD('Burglary',   2, [[0.999],[0.001]])
cpd_e = TabularCPD('Earthquake', 2, [[0.998],[0.002]])

# CPD with parents → evidence + evidence_card
cpd_a = TabularCPD('Alarm', 2,
    values=[[0.999,0.71,0.06,0.05],
            [0.001,0.29,0.94,0.95]],
    evidence=['Burglary','Earthquake'],
    evidence_card=[2,2])

cpd_j = TabularCPD('JohnCalls', 2,
    values=[[0.95,0.10],
            [0.05,0.90]],
    evidence=['Alarm'], evidence_card=[2])

cpd_m = TabularCPD('MaryCalls', 2,
    values=[[0.99,0.30],
            [0.01,0.70]],
    evidence=['Alarm'], evidence_card=[2])

# STEP 3: Add + Verify
model.add_cpds(cpd_b, cpd_e, cpd_a, cpd_j, cpd_m)
assert model.check_model()
print("Bayesian model valid ✅")

# STEP 4: Query (inference)
infer = VariableElimination(model)
result = infer.query(
    variables=['Burglary'],
    evidence={'JohnCalls':1, 'MaryCalls':1}
)
print(result)

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# LOAD
df = pd.read_csv("file.csv", sep=';')

# ENCODE
le = LabelEncoder()
for col in ['job','marital','education','y']:
    df[col] = le.fit_transform(df[col])

# SPLIT
X = df.drop('y', axis=1)
y = df['y']
X_train,X_test,y_train,y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# DECISION TREE
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
print(f"DT  Train: {accuracy_score(y_train, dt.predict(X_train)):.4f}")
print(f"DT  Test:  {accuracy_score(y_test,  dt.predict(X_test)):.4f}")

# RANDOM FOREST
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print(f"RF  Train: {accuracy_score(y_train, rf.predict(X_train)):.4f}")
print(f"RF  Test:  {accuracy_score(y_test,  rf.predict(X_test)):.4f}")

# SVM
svm = SVC(random_state=42)
svm.fit(X_train, y_train)
print(f"SVM Test:  {accuracy_score(y_test, svm.predict(X_test)):.4f}")

# BEST MODEL
models = [("Decision Tree",dt),("Random Forest",rf),("SVM",svm)]
best = max(models, key=lambda m: accuracy_score(y_test, m[1].predict(X_test)))
print(f"Best Model: {best[0]}")

# Naive Bayes

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# LOAD
df = pd.read_csv("Mall_Customers.csv")

# ENCODE
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# SCALE
scaler = StandardScaler()
X = df[['Age','Annual Income (k$)','Spending Score (1-100)']]
X_scaled = scaler.fit_transform(X)

# ELBOW METHOD (find best K)
inertia = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.plot(range(1,11), inertia, 'bo-')
plt.xlabel("K")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# TRAIN KMEANS
km = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = km.fit_predict(X_scaled)
print(df['Cluster'].value_counts())

# TWEAK K
for k in [3,4,5,6]:
    km2 = KMeans(n_clusters=k, random_state=42, n_init=10)
    km2.fit(X_scaled)
    print(f"K={k} → Inertia: {km2.inertia_:.2f}")

# VISUALIZE
plt.scatter(df['Annual Income (k$)'],
            df['Spending Score (1-100)'],
            c=df['Cluster'], cmap='viridis', s=50)
plt.title("Customer Clusters")
plt.colorbar()
plt.show()