import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
import dagshub
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt 
import seaborn as sns

# Set tracking URI to MLflow server
mlflow.set_tracking_uri('https://dagshub.com/amulyasingh02/MLOPS-EXPERIMENTS-WITH-MLFLOW.mlflow')
#Dagshub initialiation
dagshub.init(repo_name='MLOPS-EXPERIMENTS-WITH-MLFLOW',repo_owner='amulyasingh02',mlflow=True)
wine=load_wine()
x = wine.data
y = wine.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.10,random_state=42)

max_depth=10
n_estimators=10

mlflow.set_experiment("mlflow-exp-tracking-1")
with mlflow.start_run():
    rf=RandomForestClassifier(max_depth=max_depth,n_estimators=n_estimators)
    rf.fit(x_train,y_train)
    
    y_pred=rf.predict(x_test)
    acuracy=accuracy_score(y_test,y_pred)
    mlflow.log_metric('accuracy',acuracy)
    mlflow.log_param('max_depth',max_depth)
    mlflow.log_param('n_estimator',n_estimators)

    cm=confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm,annot=True,fmt='d',cmap="Blues",xticklabels=wine.target_names,yticklabels=wine.target_names)
    plt.ylabel("Actual")
    plt.xlabel("predicted")
    plt.title("Confusion matrix ")
    plt.savefig("confusion-matrix.png")
    plt.plot()
    mlflow.log_artifact("confusion-matrix.png")
    mlflow.log_artifact(__file__)
    print (acuracy)
    mlflow.set_tags({'Author':"Amulya","Project":'Wine clasfication'}) 
    mlflow.sklearn.log_model(rf,"Rando-Forest-Model")