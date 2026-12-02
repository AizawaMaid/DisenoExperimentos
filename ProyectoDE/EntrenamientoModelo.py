import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler,RobustScaler,PowerTransformer
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.impute import SimpleImputer  # <--- Importante para rellenar los NaN


class EntrenamientoModelo:
    def __init__(self,datos=None,x=None,y=None):
        self.SEED = 42  # Semilla fija para garantizar reproducibilidad
        
        if datos is None:
            self.X = x
            self.y = y
        else:
            self.datos=datos
            self.X = datos.data.features
            self.y = datos.data.targets
            #print(f"entre:{self.X}")

            # --- CORRECCIÓN PARA MULTILABEL ---
        # Verificamos si y está en formato multilabel-indicator y lo convertimos a multiclase/binario si es necesario
        if isinstance(self.y, pd.DataFrame) and self.y.shape[1] > 1:
            # Si tiene múltiples columnas, asumimos que es one-hot y obtenemos el índice de la columna activa
            self.y = self.y.idxmax(axis=1)
        elif isinstance(self.y, np.ndarray) and self.y.ndim > 1:
            self.y = np.argmax(self.y, axis=1)
            
        # Asegurarnos de que sea una Serie o arreglo 1D plano
        if isinstance(self.y, pd.DataFrame):
            self.y = self.y.iloc[:, 0]


            

    def aplicar_preprocesamiento(self,X_train,X_test,pre):

        # 1. Imputación de valores NaN (usando la media del train para evitar data leakage)
        imputer = SimpleImputer(strategy='mean')
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)
    
        if(pre=='Standar_scaler'):
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
        elif(pre=='Robust_scaler'):
            robust_scaler=RobustScaler()
            X_train_scaled = robust_scaler.fit_transform(X_train)
            X_test_scaled = robust_scaler.transform(X_test)
            
        elif(pre=='Power_transformer'):
            Power_transformer=PowerTransformer()
            X_train_scaled = Power_transformer.fit_transform(X_train)
            X_test_scaled = Power_transformer.transform(X_test)

        else:
            X_train_scaled=X_train
            X_test_scaled=X_test


        return X_train_scaled,X_test_scaled



    def aplicar_modelo(self,X_train_scaled, X_test_scaled, y_train, algoritmo):

        if (algoritmo == 'SVM'):
            # D. Instanciación y entrenamiento del clasificador SVM
            modelo = SVC(kernel="rbf", random_state=42)
            modelo.fit(X_train_scaled, y_train)

            # E. Generación de predicciones tanto en entrenamiento como en validación
            y_train_pred = modelo.predict(X_train_scaled)
            y_test_pred = modelo.predict(X_test_scaled)
            
        elif (algoritmo == 'RF'):
            # D. Instanciación y entrenamiento de Random Forest Classifier
            modelo = RandomForestClassifier(random_state=42)
            modelo.fit(X_train_scaled, y_train)

            # E. Generación de predicciones tanto en entrenamiento como en validación
            y_train_pred = modelo.predict(X_train_scaled)
            y_test_pred = modelo.predict(X_test_scaled)
                
        elif (algoritmo == 'GAUSS'):
            # D. Instanciación y entrenamiento de Gaussian Naive Bayes
            modelo = GaussianNB()
            modelo.fit(X_train_scaled, y_train)

            # E. Generación de predicciones tanto en entrenamiento como en validación
            y_train_pred = modelo.predict(X_train_scaled)
            y_test_pred = modelo.predict(X_test_scaled)

        else:
            # D. Instanciación y entrenamiento del clasificador K-Nearest Neighbors (k=5 vecinos por defecto)
            modelo_knn = KNeighborsClassifier(n_neighbors=5)
            modelo_knn.fit(X_train_scaled, y_train)

            # E. Generación de predicciones tanto en entrenamiento como en validación
            y_train_pred = modelo_knn.predict(X_train_scaled)
            y_test_pred = modelo_knn.predict(X_test_scaled)
            
        return y_train_pred, y_test_pred

    


    def calcular_fold(self, preprocesamiento, algoritmo):
        
        # -------------------------------------------------------------------------
        # 1. Configuración de Stratified 10-Fold Cross-Validation
        # -------------------------------------------------------------------------
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=self.SEED)

        # Lista para almacenar únicamente el F1 de cada uno de los 10 folds
        f1_scores = []

        # print(f"Ejecutando Validación Cruzada Estratificada (10-Fold) - {algoritmo}:\n")

        # -------------------------------------------------------------------------
        # 2. Ciclo explícito sobre cada partición (fold)
        # -------------------------------------------------------------------------
        for fold, (train_idx, test_idx) in enumerate(skf.split(self.X, self.y), start=1):

            # A. Separación física de entrenamiento y test
            X_train = self.X.iloc[train_idx].to_numpy()
            X_test = self.X.iloc[test_idx].to_numpy()

            # Aplanamos y_train y y_test a un arreglo 1D (n,)
            y_train = self.y.iloc[train_idx].to_numpy().ravel()
            y_test = self.y.iloc[test_idx].to_numpy().ravel()

            # AQUI SE APLICA EL PREPROCESAMIENTO
            X_train_scaled, X_test_scaled = self.aplicar_preprocesamiento(X_train, X_test, preprocesamiento)

            # AQUI SE APLICA EL MODELO
            y_train_pred, y_test_pred = self.aplicar_modelo(X_train_scaled, X_test_scaled, y_train, algoritmo)

            # F. Cálculo de métrica de desempeño (F1-Macro) en este pliegue
            test_f1 = f1_score(y_test, y_test_pred, average="macro")

            # G. Guardamos el F1 en la lista
            f1_scores.append(test_f1)

            # print(f"Fold: {fold} Test F1-Macro: {test_f1:.4f}")

        # -------------------------------------------------------------------------
        # 3. Retorno de la lista con los 10 valores de F1
        # -------------------------------------------------------------------------
        return f1_scores



   

