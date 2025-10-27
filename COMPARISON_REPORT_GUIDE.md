# Guía de Reporte de Comparación

Guía completa del reporte de comparación entre predicciones basadas en reglas y ML.

## Resumen

El reporte de comparación proporciona análisis visual y estadístico detallado de las diferencias entre las predicciones de churn basadas en reglas y las basadas en ML. Ayuda a entender:

- Qué tan bien aprendió el modelo ML la regla
- Dónde concuerdan/discrepan las predicciones
- Distribuciones de características por tipo de predicción
- Características de rendimiento del modelo

## Inicio Rápido

```bash
cd src

# Generar reporte
python comparison_report.py

# O vía pipeline principal
python main.py --report

# Flujo completo
python main.py --rules --predict --report
```

## Archivos Generados

El reporte crea un directorio con timestamp y 2 archivos:

```
results/comparison_report_YYYYMMDD_HHMMSS/
├── reporte_comparacion_churn.pdf      # PDF de 5 páginas con todas las visualizaciones
└── 00_resumen_reporte.txt             # Resumen de texto detallado
```

### Formato de Salida

**Idioma**: Todo el contenido está en Español Chileno (títulos, etiquetas, texto)

**PDF**: Documento profesional de 5 páginas, listo para presentaciones de clase

**Texto**: Resumen estadístico completo con recomendaciones

## Contenido del PDF (5 Páginas)

### Página 1: Análisis de Concordancia

**Propósito**: Mostrar con qué frecuencia concuerdan las predicciones basadas en reglas y ML

**Gráficos**:
- **Matriz de Confusión**: Predicciones de Regla vs ML
- **Tasa de Concordancia**: Porcentaje general de predicciones coincidentes
- **Concordancia por Probabilidad ML**: Cómo varía la concordancia con la confianza
- **Desglose de Discrepancias**: Tipos de desajustes

**Qué buscar**:
- Alta concordancia (>95%) indica que ML aprendió bien la regla
- Baja concordancia sugiere que ML encontró patrones adicionales
- Discrepancias en probabilidades altas/bajas son casos límite interesantes

**Ejemplo de interpretación**:
- Concordancia del 70.9% = ML encuentra 199 clientes con churn que la regla no detecta
- Esto demuestra el valor de ML sobre reglas simples

### Página 2: Distribución de Probabilidad

**Propósito**: Analizar puntajes de probabilidad ML por predicción de regla

**Gráficos**:
- **Histograma**: Distribución de probabilidades por categoría de regla
- **Box Plot**: Resumen estadístico de probabilidades
- **Violin Plot**: Distribución de densidad
- **Distribución Acumulativa**: Acumulación de probabilidad

**Qué buscar**:
- Separación clara entre churned/retenidos indica señal fuerte
- Superposición sugiere incertidumbre o patrones complejos
- Probabilidades cerca de 0.5 indican casos límite

**Interpretación**:
- Clientes con "Regla: Churn" tienen probabilidad ML promedio de 0.557
- Clientes con "Regla: Sin Churn" tienen probabilidad ML promedio de 0.297
- Esta separación confirma que ML utiliza información adicional

### Página 3: Análisis de Características

**Propósito**: Mostrar cómo difieren las características según concordancia de predicción

**Gráficos**: Histogramas para 6 características clave:
- `monthly_active_days` (Días Activos Mensuales)
- `last_login_days_ago` (Último Login días atrás)
- `sessions_per_month` (Sesiones por Mes)
- `total_spent_clp` (Gasto Total CLP)
- `support_tickets` (Tickets de Soporte)
- `monthly_income_clp` (Ingreso Mensual CLP)

**Categorías**:
- **Ambos Concuerdan** (verde): Regla y ML predicen el mismo resultado
- **Regla: Churn, ML: No** (naranja): Regla dice churn pero ML no
- **Regla: No, ML: Churn** (púrpura): ML dice churn pero regla no

**Qué buscar**:
- Características que separan categorías de concordancia
- Posibles nuevas características para refinamiento de reglas
- Valores atípicos en casos de discrepancia

**Hallazgo clave**:
- Los 199 clientes que ML detecta pero regla no suelen tener:
  - Gasto bajo (< 50,000 CLP)
  - Muchos tickets de soporte (> 5)
  - Sesiones cortas (< 20 min)
- Estos son los patrones adicionales que ML aprende

### Página 4: Análisis de Condiciones

**Propósito**: Visualizar cómo se relacionan las condiciones de regla con las predicciones

**Gráficos**:
- **Scatter Plot**: Días activos vs Último login con umbrales de regla
- **Desglose de Condiciones**: Conteo por combinación de condiciones
- **Probabilidad ML por Condición**: Box plots por estado de condición
- **Nivel de Riesgo ML**: Comparación de niveles de riesgo por predicción de regla

**Umbrales de Regla**:
- **Condición 1**: `monthly_active_days < 3` (línea vertical roja)
- **Condición 2**: `last_login_days_ago > 30` (línea horizontal azul)
- **Churn**: Ambas condiciones cumplidas

**Qué buscar**:
- Clientes en cuadrante inferior derecho: cumplen ambas condiciones (Churn)
- Clientes fuera del cuadrante pero con alta probabilidad ML: patrones ocultos
- Distribución de niveles de riesgo ML entre categorías de regla

**Insight de datos complejos**:
- 201 clientes cumplen ambas condiciones de regla
- 36 clientes cumplen solo Condición 1 (baja actividad pero login reciente)
- 187 clientes cumplen solo Condición 2 (sin login pero aún activos)
- 576 clientes no cumplen ninguna condición

### Página 5: Métricas de Rendimiento

**Propósito**: Comparar rendimiento de enfoques basados en reglas vs ML contra churn REAL

**Gráficos (layout 3x2)**:

**Fila 1: Matrices de Confusión**
- **Matriz de Confusión: Modelo Basado en Reglas** (colormap Blues)
  - Compara predicciones de regla vs churn REAL (ground truth del modelo de 6 factores)
  - Muestra TP, FP, FN, TN debajo de la matriz
  - Incluye etiquetas en español para ejes
- **Matriz de Confusión: Modelo Basado en ML** (colormap Reds)
  - Compara predicciones ML vs churn REAL
  - Muestra TP, FP, FN, TN debajo de la matriz
  - Permite comparación visual directa con matriz de reglas

**Fila 2: Métricas Comparativas**
- **Comparación de Métricas**: Gráfico de barras con Precisión, Recall, F1-Score (regla vs ML)
  - Valores numéricos mostrados encima de cada barra
  - Todas las métricas calculadas contra churn REAL (no contra la regla)
- **Curva ROC**: Curva característica operativa del receptor con AUC
  - Solo para ML (regla es determinística)
  - Línea de referencia aleatoria incluida

**Fila 3: Resumen**
- **Distribución de Predicciones**: Conteo de predicciones (Churn Real vs Regla vs ML)
  - Muestra los 3 enfoques lado a lado para comparación
  - Barras con conteos exactos
- **Tabla de Estadísticas**: Resumen de concordancia
  - Total clientes, Churn REAL, Churn Regla, Churn ML, Concordancia Regla-ML

**Métricas explicadas**:
- **Precisión**: De las predicciones de churn, ¿cuántas son correctas?
- **Recall**: De todos los churners REALES (modelo 6 factores), ¿cuántos detectamos?
- **F1-Score**: Media armónica de precisión y recall
- **AUC-ROC**: Área bajo la curva (1.0 = perfecto, 0.5 = aleatorio)
- **TP (True Positives)**: Churners reales correctamente identificados
- **FP (False Positives)**: Falsos positivos (predijo churn pero no churnó)
- **FN (False Negatives)**: Falsos negativos (no predijo churn pero sí churnó)
- **TN (True Negatives)**: No-churners correctamente identificados

**Resultados típicos** (datos sintéticos complejos con modelo de 6 factores):
- **Churn REAL**: 321 clientes (32.1%) - Ground truth del modelo complejo
- **Regla**: Predice 201 churned (20.1%)
  - Precisión: ~0.54, Recall: ~0.34, F1: ~0.42
  - Solo detecta 109 de 321 churners reales (34% recall)
  - Matriz: muchos falsos negativos (212 churners no detectados)
- **ML**: Predice 308 churned (30.8%)
  - Precisión: ~0.90, Recall: ~0.86, F1: ~0.88
  - Detecta 276 de 321 churners reales (86% recall)
  - Matriz: pocos falsos negativos (45 churners no detectados)
- **AUC-ROC de ML**: ~0.61 (mejor que aleatorio, espacio para mejora)

**Interpretación**:
- Las matrices de confusión muestran VISUALMENTE por qué ML supera a la regla
- La regla simple (2 factores) es transparente pero PIERDE 212 churners reales
- ML (14 características) captura la complejidad del modelo de 6 factores
- Enfoque híbrido recomendado: regla para baseline + ML para precisión

## Resumen de Texto (00_resumen_reporte.txt)

El archivo de texto complementa el PDF con estadísticas detalladas:

### Secciones incluidas:

1. **Estadísticas Generales**
   - Total de clientes analizados
   - Predicciones basadas en reglas (churned/retenidos)
   - Predicciones basadas en ML (churned/retenidos)

2. **Análisis de Concordancia**
   - Tasa de concordancia general
   - Desglose de discrepancias con probabilidades promedio
   - Identificación de casos donde ML supera a la regla

3. **Análisis de Condiciones de Regla**
   - Cumplimiento de Condición 1 (días activos)
   - Cumplimiento de Condición 2 (último login)
   - Combinaciones de condiciones

4. **Análisis de Probabilidad ML**
   - Estadísticas de probabilidad para clientes churned según regla
   - Estadísticas de probabilidad para clientes retenidos según regla
   - Distribución de nivel de riesgo ML

5. **Hallazgos Clave**
   - Resumen de concordancia
   - Simplicidad de regla vs complejidad de ML
   - Confianza de ML (rango de probabilidades)
   - Uso de características

6. **Recomendaciones**
   - Usar regla para evaluaciones baseline rápidas
   - Usar probabilidades ML para priorizar acercamiento
   - Investigar casos de discrepancia
   - Considerar enfoque híbrido

## Casos de Uso

### 1. Presentaciones de Clase

**Escenario**: Demostrar ventajas de ML sobre reglas simples

**Cómo usar**:
1. Generar reporte: `python main.py --report`
2. Abrir PDF: `open results/comparison_report_*/reporte_comparacion_churn.pdf`
3. Presentar cada página explicando los conceptos
4. Usar texto en español para audiencia chilena

**Puntos clave para destacar**:
- Página 1: ML encuentra 199 clientes adicionales con riesgo
- Página 2: Separación de probabilidades demuestra aprendizaje
- Página 3: Características adicionales (gasto, soporte) importan
- Página 4: Patrones complejos más allá de 2 condiciones simples
- Página 5: Tradeoff entre transparencia y precisión

### 2. Reportes a Stakeholders

**Escenario**: Justificar inversión en ML vs reglas manuales

**Cómo usar**:
1. Entregar PDF profesional con análisis completo
2. Incluir resumen de texto con estadísticas específicas
3. Enfatizar 199 clientes ocultos que generan valor
4. Mostrar curva ROC para demostrar mejora cuantificable

**Mensaje clave**:
- Regla simple: detecta 201 churners (20.1%)
- ML: detecta 308 churners (30.8%)
- Valor: 107 clientes adicionales para retención (35% más)

### 3. Debugging de Modelos

**Escenario**: Entender por qué ML y reglas discrepan

**Cómo usar**:
1. Generar reporte después de entrenar modelo
2. Revisar Página 3 (características) para ver qué diferencia los casos
3. Analizar Página 4 (condiciones) para identificar patrones
4. Usar resumen de texto para casos específicos

**Preguntas a responder**:
- ¿Por qué 92 clientes: Regla dice churn, ML dice no?
  → Probabilidad ML promedio: 0.156 (factores compensatorios)
- ¿Por qué 199 clientes: ML dice churn, regla dice no?
  → Probabilidad ML promedio: 0.854 (patrones ocultos fuertes)

### 4. Refinamiento de Reglas

**Escenario**: Mejorar regla simple basándose en insights de ML

**Cómo usar**:
1. Analizar características en Página 3 de discrepancias
2. Identificar umbrales adicionales (ej: gasto < 50K, tickets > 5)
3. Proponer regla mejorada con 4-6 condiciones
4. Validar con nuevo reporte de comparación

**Proceso iterativo**:
```bash
# 1. Reporte inicial
python main.py --report

# 2. Analizar discrepancias
cat results/comparison_report_*/00_resumen_reporte.txt

# 3. Ajustar regla en config.py
# 4. Regenerar y comparar
python main.py --generate --rules --predict --report
```

## Interpretación Avanzada

### Lectura de Concordancia del 70%

**¿Es bueno o malo?**
- **Bueno**: Demuestra que ML añade valor (30% de discrepancia = nuevo aprendizaje)
- **Malo sería 100%**: Significaría que ML solo aprendió la regla, sin valor adicional

**En este caso**:
- 70.9% de concordancia es realista
- 29.1% de discrepancia contiene insights valiosos
- ML encuentra 199 clientes ocultos (casos que regla pierde)

### Análisis de los 199 Clientes Ocultos

Estos clientes tienen churn predicho por ML pero no por regla:

**Perfil típico**:
- No cumplen ambas condiciones de regla
- PERO tienen otros indicadores de riesgo:
  - Gasto muy bajo (< 50,000 CLP)
  - Muchos tickets de soporte (> 5)
  - Sesiones cortas (< 20 min)
  - Cuenta gratuita con pocas funciones usadas (< 3)
  - Nuevos usuarios con poco engagement

**Valor de negocio**:
- Probabilidad ML promedio: 0.854 (muy alta confianza)
- Representan 19.9% del total de clientes
- Sin ML, estos clientes serían ignorados hasta que churnen
- Con ML, pueden ser contactados proactivamente

### Análisis de los 92 Clientes Ambiguos

Estos clientes tienen churn predicho por regla pero no por ML:

**Perfil típico**:
- Cumplen ambas condiciones de regla (baja actividad + sin login)
- PERO tienen factores compensatorios:
  - Gasto alto (> 200,000 CLP)
  - Pocos tickets de soporte (0-2)
  - Sesiones largas cuando se conectan (> 60 min)
  - Cuenta premium

**Interpretación**:
- Probabilidad ML promedio: 0.156 (baja confianza en churn)
- Pueden ser usuarios legítimos con patrones de uso esporádico
- Falsos positivos de la regla simple
- ML evita molestarlos innecesariamente

## Mejores Prácticas

### 1. Frecuencia de Generación

**Recomendación**: Generar reporte en estos momentos:

- ✅ Después de cada reentrenamiento del modelo
- ✅ Al cambiar la regla de churn
- ✅ Mensualmente como parte del monitoreo
- ✅ Antes de presentaciones a stakeholders

### 2. Compartir Reportes

**Audiencias**:
- **Técnica**: Compartir PDF completo + texto
- **Ejecutiva**: Solo Página 5 (métricas) + resumen de valor
- **Producto**: Páginas 3-4 (características/condiciones) para roadmap

### 3. Versionado

Mantener histórico de reportes:
```bash
# Los reportes tienen timestamp automático
results/comparison_report_20251027_161033/
results/comparison_report_20251028_093045/
results/comparison_report_20251029_140512/

# Esto permite comparar evolución del modelo
```

### 4. Integración con Pipeline

Agregar generación automática de reporte:
```bash
# En flujo completo
python main.py --all  # Ya NO incluye --report por defecto

# Para incluir reporte en pipeline automático
python main.py --generate --train --predict --report
```

## Limitaciones y Consideraciones

### Datos Sintéticos

**Advertencia**: Este reporte usa datos sintéticos generados con 6 factores probabilísticos

**Implicaciones**:
- Métricas de rendimiento son relativas a regla, no ground truth absoluto
- En producción, usarías etiquetas reales de churn
- Concordancia del 70% es diseñada, no orgánica

**Para datos reales**:
- Reemplazar validación contra regla por validación contra churns históricos
- Usar test set holdout verdadero
- Calcular métricas de negocio (ROI de retención)

### Idioma y Localización

**Español Chileno**:
- Vocabulario adaptado para audiencia local
- Terminología técnica en español (ej: "churned" → "con churn")
- Formato de moneda en CLP

**Para otras localizaciones**:
- Editar strings en `comparison_report.py`
- Mantener estructura de PDF
- Ajustar formatos de número/moneda

### Rendimiento

**Generación de PDF**:
- Tiempo: ~5-10 segundos para 1000 clientes
- Tamaño: ~80-100 KB por PDF
- Memoria: Razonable para datasets < 100K clientes

**Para datasets grandes**:
- Considerar muestreo para visualizaciones
- Generar estadísticas completas en texto
- Limitar scatter plots a subconjunto representativo

## Resolución de Problemas

### Error: "No se encontraron predicciones"

```bash
# Asegurar que ambos archivos existen
ls -la predictions/

# Debe mostrar:
# - rule_based_predictions_*.csv
# - churn_predictions_*.csv

# Si faltan, generar primero
python main.py --rules      # Para reglas
python main.py --predict    # Para ML
```

### Advertencias de Matplotlib

```
MatplotlibDeprecationWarning: The 'labels' parameter...
FutureWarning: The default of observed=False...
```

**Solución**: Estas advertencias no afectan el resultado, solo indican futuras actualizaciones de bibliotecas. Pueden ignorarse.

### PDF no se abre

**Verificar**:
```bash
# Verificar que PDF se generó
ls -lh results/comparison_report_*/reporte_comparacion_churn.pdf

# Verificar tamaño (debe ser ~80-100 KB)
# Si es 0 KB, revisar logs de error

# Probar abrir manualmente
open results/comparison_report_*/reporte_comparacion_churn.pdf
```

## Referencia Rápida

### Comandos Esenciales

```bash
# Generar reporte completo
cd src && python main.py --report

# Ver resumen de texto
cat ../results/comparison_report_*/00_resumen_reporte.txt

# Abrir PDF (macOS)
open ../results/comparison_report_*/reporte_comparacion_churn.pdf

# Abrir PDF (Linux)
xdg-open ../results/comparison_report_*/reporte_comparacion_churn.pdf
```

### Archivos de Entrada

- `predictions/rule_based_predictions_YYYYMMDD.csv` (requerido)
- `predictions/churn_predictions_YYYYMMDD.csv` (requerido)

### Archivos de Salida

- `results/comparison_report_YYYYMMDD_HHMMSS/reporte_comparacion_churn.pdf`
- `results/comparison_report_YYYYMMDD_HHMMSS/00_resumen_reporte.txt`

### Configuración

Editar `src/comparison_report.py` para personalizar:
- Colores de gráficos
- Idioma de etiquetas
- Número de características mostradas
- Tamaño de figuras

## Resumen

El reporte de comparación proporciona análisis integral de predicciones basadas en reglas vs ML:

✅ **Formato PDF profesional** en español chileno
✅ **5 páginas de visualizaciones** listas para presentar
✅ **Resumen de texto detallado** con estadísticas
✅ **Análisis de concordancia** y casos de discrepancia
✅ **Insights accionables** para mejora de modelos

Use este reporte para demostrar el valor de ML, entender comportamiento del modelo, y justificar decisiones de producto.

Para más información sobre el modelo de churn complejo, ver `COMPLEX_CHURN_MODEL.md`.
