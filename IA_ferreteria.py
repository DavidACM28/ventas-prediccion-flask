import os
import mysql.connector
from flask import Flask, jsonify
import pandas as pd
import numpy as np

app = Flask(__name__)

DB_CONFIG = {
    'host': os.environ.get('DB_HOST'),
    'user': os.environ.get('DB_USER'),
    'password': os.environ.get('DB_PASSWORD'),
    'database': os.environ.get('DB_NAME'),
    'port': int(os.environ.get('DB_PORT', 20860))
}

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

@app.route('/predict', methods=['GET'])
def predecir_compras():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)

        query_ventas = """
            SELECT 
                p.idProducto,
                p.nombreProducto,
                p.cantidadProducto AS stock_actual,
                DATE_FORMAT(v.fechaVenta, '%Y-%m') AS mes,
                SUM(dv.cantidadProducto) AS ventas_mes
            FROM venta v
            JOIN detalleventa dv ON v.idVenta = dv.idVenta
            JOIN producto p ON dv.idProducto = p.idProducto
            GROUP BY p.idProducto, mes
            ORDER BY p.idProducto, mes;
        """

        df = pd.read_sql(query_ventas, conn)
        conn.close()

        if df.empty:
            return jsonify({'error': 'No hay suficientes registros de venta para generar predicciones.'}), 400

        # promedio por producto
        df_promedio = df.groupby(
            ['idProducto', 'nombreProducto', 'stock_actual']
        )['ventas_mes'].mean().reset_index()
        df_promedio.rename(columns={'ventas_mes': 'promedio_ventas'}, inplace=True)

        # cálculo directo sin scikit-learn
        df_promedio['recomendado_comprar'] = np.maximum(
            (df_promedio['promedio_ventas'] * 1.2 - df_promedio['stock_actual']).round().astype(int),
            0
        )

        df_filtrado = df_promedio[df_promedio['recomendado_comprar'] > 10]

        resultado = df_filtrado[
            ['nombreProducto', 'stock_actual', 'promedio_ventas', 'recomendado_comprar']
        ].to_dict(orient='records')

        return jsonify(resultado)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5001))
    app.run(host='0.0.0.0', port=port, debug=True)
