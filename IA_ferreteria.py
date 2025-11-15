import mysql.connector
from flask import Flask, jsonify
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np
import os

app = Flask(__name__)

# Configuración de conexión a MySQL
DB_CONFIG = {
    'host': os.environ.get('DB_HOST'),
    'user': os.environ.get('DB_USER'),
    'password': os.environ.get('DB_PASSWORD'),
    'database': os.environ.get('DB_NAME'),
}

@app.route('/predict', methods=['GET'])
def predecir_compras():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)

        # === 1. Obtener datos de ventas mensuales ===
        query_ventas = """
            SELECT 
                p.idProducto,
                p.nombreProducto,
                p.cantidadProducto AS stock_actual,
                DATE_FORMAT(v.fechaVenta, '%Y-%m') AS mes,
                SUM(dv.cantidadProducto) AS ventas_mes
            FROM venta v
            JOIN detalleVenta dv ON v.idVenta = dv.idVenta
            JOIN producto p ON dv.idProducto = p.idProducto
            GROUP BY p.idProducto, mes
            ORDER BY p.idProducto, mes;
        """

        df = pd.read_sql(query_ventas, conn)
        conn.close()

        if df.empty:
            return jsonify({'error': 'No hay suficientes registros de venta para generar predicciones.'}), 400

        # === 2. Agrupar por producto y calcular promedio mensual de ventas ===
        df_promedio = df.groupby(['idProducto', 'nombreProducto', 'stock_actual'])['ventas_mes'].mean().reset_index()
        df_promedio.rename(columns={'ventas_mes': 'promedio_ventas'}, inplace=True)

        # === 3. Crear modelo de predicción simple ===
        X = df_promedio[['promedio_ventas', 'stock_actual']]
        y = np.maximum(df_promedio['promedio_ventas'] * 1.2 - df_promedio['stock_actual'], 0)
        modelo = LinearRegression().fit(X, y)

        # === 4. Generar predicción ===
        predicciones = modelo.predict(X)
        df_promedio['recomendado_comprar'] = np.maximum(predicciones.round().astype(int), 0)

        # === 5. Filtrar solo productos con recomendación > 10 ===
        df_filtrado = df_promedio[df_promedio['recomendado_comprar'] > 10]

        # === 6. Resultado final ===
        resultado = df_filtrado[['nombreProducto', 'stock_actual', 'promedio_ventas', 'recomendado_comprar']].to_dict(orient='records')
        return jsonify(resultado)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(port=5001, debug=True)
