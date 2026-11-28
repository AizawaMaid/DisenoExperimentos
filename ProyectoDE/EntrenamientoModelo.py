import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler,RobustScaler,PowerTransformer
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


class EntrenamientoModelo:

    def __init__(self,datos):
        self.datos=datos

        self.SEED = 42  # Semilla fija para garantizar reproducibilidad

        self.X = datos.data.features
        self.y = datos.data.targets

        self.serie_y = self.y[self.y.columns.tolist()]

        conteo = self.serie_y.value_counts()
        proporcion = self.serie_y.value_counts(normalize=True) * 100
        distribucion = pd.DataFrame(
            {
                "Calidad (Clase)": conteo.index,
                "Frecuencia (n)": conteo.values,
                "Porcentaje (%)": proporcion.values.round(2),
            }
        )

        print(f"Total de muestras: {len(self.y)}")
        print("\nDistribución de clases (Diagnosis):")
        print(distribucion)





    def aplicar_preprocesamiento(self,X_train,X_test,pre):
    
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

        print(f"Ejecutando Validación Cruzada Estratificada (10-Fold) - {algoritmo}:\n")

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

            print(f"Fold: {fold} Test F1-Macro: {test_f1:.4f}")

        # -------------------------------------------------------------------------
        # 3. Retorno de la lista con los 10 valores de F1
        # -------------------------------------------------------------------------
        return f1_scores



   

