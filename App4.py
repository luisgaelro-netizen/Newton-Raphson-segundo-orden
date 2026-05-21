import streamlit as st
import sympy as sp
import numpy as np
import pandas as pd

# Configuracion de la pagina
st.set_page_config(layout="wide")

# Panel de entrada y presentacion
st.title("Calculadora de Resolucion de Ecuaciones No Lineales (Newton-Raphson 2do Orden)")
st.write("Introduzca la funcion, la aproximacion inicial y las tolerancias. Este metodo optimiza la convergencia utilizando la primera y segunda derivada de la funcion.")

# Formularios de captura de datos
expr_str = st.text_input("Funcion matematica f(x):", value="x**3 + x**2 - 10", key="funcion_nr2")

col1, col2, col3 = st.columns(3)
with col1:
    x0 = st.number_input("Aproximacion inicial (x0):", value=2.0, format="%.4f", key="x0_nr2")
with col2:
    tol = st.number_input("Tolerancia (Tol):", value=0.01, format="%.6f", step=0.0001, key="tol_nr2")
with col3:
    max_iter = st.number_input("Maximo de iteraciones:", value=50, min_value=1, max_value=200, step=1, key="max_iter_nr2")

# Ejecucion del proceso de calculo
if st.button("Ejecutar Calculos"):
    try:
        # Reemplazo de sintaxis para compatibilidad de potencias
        clean_expr = expr_str.replace('^', '**')
        
        # Procesamiento simbolico de la funcion, primera y segunda derivada
        x = sp.symbols('x')
        f_expr = sp.sympify(clean_expr)
        df_expr = sp.diff(f_expr, x)
        d2f_expr = sp.diff(f_expr, x, 2)
        
        # Conversion a funciones numericas optimizadas
        f = sp.lambdify(x, f_expr, 'numpy')
        df = sp.lambdify(x, df_expr, 'numpy')
        d2f = sp.lambdify(x, d2f_expr, 'numpy')

        historial = []
        xn = float(x0)
        raiz_encontrada = False
        iteraciones_totales = 0

        # Algoritmo iterativo de Newton-Raphson de 2do Orden
        for i in range(1, int(max_iter) + 1):
            try:
                fx = float(f(xn))
                dfx = float(df(xn))
                d2fx = float(d2f(xn))
            except Exception:
                st.error(f"Error de evaluacion en x = {xn}. El valor se encuentra fuera del dominio matematico de la funcion.")
                st.stop()

            # Si ya estamos encima de la raiz, detenemos el proceso con exito
            if abs(fx) < 1e-12:
                raiz_encontrada = True
                raiz_final = xn
                iteraciones_totales = i - 1 if i > 1 else 1
                break

            # Validaciones criticas para evitar divisiones por cero en la formula de 2do orden
            if abs(dfx) < 1e-12:
                st.error(f"El metodo se detuvo en la iteracion {i}. La primera derivada f'(x) es cercana a cero ({dfx:.4e}), impidiendo el calculo.")
                st.stop()

            # Formula de segundo orden
            try:
                inv_dx = -(dfx / fx) + 0.5 * (d2fx / dfx)
                if abs(inv_dx) < 1e-12:
                    st.error(f"Error matematico en la iteracion {i}: El denominador de la correccion es cero.")
                    st.stop()
                dx = 1 / inv_dx
            except ZeroDivisionError:
                st.error(f"Division por cero detectada en los componentes de la formula de segundo orden.")
                st.stop()

            x1 = xn + dx
            error = abs(dx)
            cumple_tol = "Cumplida" if error < tol else "Pendiente"

            # Registro de datos en el historial
            historial.append({
                "Iteracion (i)": i,
                "Aproximacion (xn)": round(xn, 6),
                "f(xn)": round(fx, 6),
                "f'(xn)": round(dfx, 6),
                "f''(xn)": round(d2fx, 6),
                "Siguiente (x1)": round(x1, 6),
                "Estado": cumple_tol
            })

            if error < tol:
                raiz_encontrada = True
                raiz_final = x1
                iteraciones_totales = i
                break
            
            xn = x1

        # Despliegue de resultados en formato tabular
        st.markdown("### Tabla de Convergencia de Segundo Orden")
        df_historial = pd.DataFrame(historial)
        st.dataframe(df_historial, use_container_width=True)

        # Resumen ejecutivo de metricas finales
        st.markdown("### Resultados Finales")
        if raiz_encontrada:
            c1, c2 = st.columns(2)
            with c1:
                st.metric(label="Raiz Aproximada Encontrada", value=f"{raiz_final:.6f}")
            with c2:
                st.metric(label="Iteraciones Requeridas", value=str(iteraciones_totales))
        else:
            st.warning(f"Se alcanzo el limite maximo de iteraciones ({max_iter}) sin satisfacer el criterio de tolerancia.")

        st.markdown("---")
        # Boton para reiniciar la aplicacion
        if st.button("Volver a empezar", key="reset_nr2"):
            st.session_state.clear()
            st.rerun()

    except Exception as e:
        st.error(f"Error en el analisis de la expresion algebraica. Verifique la sintaxis. Detalle tecnico: {e}")