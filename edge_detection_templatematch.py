# -*- coding: utf-8 -*-
"""
Created on Tue Dec 10 15:29:50 2024

@author: Mikel
"""

import cv2
import tkinter as tk
from tkinter import filedialog, Label, Button, Entry, Scale, HORIZONTAL, Radiobutton, IntVar, Toplevel, OptionMenu, StringVar
from PIL import Image, ImageTk
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path

# 'Dimensiones de la imagen'
# CANVAS_WIDTH = 1000
# CANVAS_HEIGHT = 600

'Diccionario global para guardar configuraciones'
configuracion = {
    'equaliz': 0,           # 0 para "No", 1 para "Sí"
    'bilateral': 0,         # 0 para "No", 1 para "Sí"
    'bilateral_tam': 9,     # Valor inicial
    'bilateral_sigma': 75,  # Valor inicial
    'blurr': 1,             # Valor inicial
    'method': 0,            # 0 para "Manual", 1 para "Mean", 2 para "Gaussiano", 3 para "Canny"
    'manual': 150,     # Valor inicial
    'neighborhood': 3,      # Valor inicial
    'constant': 0,          # Valor inicial
    'canny_inf': 50,        # Valor inicial
    'canny_sup': 155,       # Valor inicial
    'canny_apert': 0,       # 0 para "No", 1 para "Sí"
    'valor_apert': 3,       # Valor inicial
    'gradiente_L2': 0,      # 0 para "No", 1 para "Sí"
    'morf_close': 0,        # Valor inicial
    'close_kernel': 5,      # Valor inicial
    'area_min': 1,          # 0 para "No", 1 para "Sí"
    'area_min_valor': 10000 # Valor inicial
}

visualizacion = {
    'todos_bordes': 0,              # 0 para "No", 1 para "Sí"
    'borde_detectado': 0,           # 0 para "No", 1 para "Sí"
}

filtros = {
    'apertura': 1,           # Valor inicial
    'interior': 0            # 0 para "No", 1 para "Sí"
}

def ResizeWithAspectRatio(image, width=None, height=None, inter=cv2.INTER_AREA):
    """
    Función para ajustar el tamaño de una imágen manteniendo la relación de
    aspecto. Se deben aportar cómo datos de entrada la imágen y una sola 
    dimensión, ya sea la altura o anchura de la foto.
    """
    dim = None
    (h, w) = image.shape[:2]

    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))

    return cv2.resize(image, dim, interpolation=inter)

def cargar_imagen_sin_errores(ruta):
    try:
        with open(ruta, 'rb') as f:
            imagen_bytes = bytearray(f.read())
            imagen_array = np.asarray(imagen_bytes, dtype=np.uint8)
            return cv2.imdecode(imagen_array, cv2.IMREAD_COLOR)
    except Exception as e:
        raise ValueError(f"No se pudo cargar la imagen desde la ruta: {ruta}. Error: {str(e)}")


def cargar_plantilla():
        
    global template_path, plantilla_label, mostrar_plantilla
    global template_binaria, template_gris
    global boton_mostrar_plantilla, boton_cargar
    
    
    # Abrir el navegador de archivos para seleccionar un archivo PNG
    archivo = filedialog.askopenfilename(
        title="Seleccionar plantilla",
        filetypes=[
            ("Image files", "*.png;*.jpg;*.jpeg;*.tiff;*.tif"),
            ("PNG files", "*.png"),
            ("JPG files", "*.jpg;*.jpeg"),
            ("TIFF files", "*.tiff;*.tif"),
            ("All files", "*.*")
        ]
    )
    if archivo:  # Si se seleccionó un archivo
        'Normaliza la ruta para evitar problemas con caracteres especiales'
        archivo = Path(archivo)
        template_path = str(archivo)
        # .....................................................................   
        plantilla_label.config(text=f"Plantilla: {os.path.basename(template_path)}")  # Mostrar solo el nombre del archivo
        mostrar_plantilla = True
        # template=cv2.imread(template_path)
        template = cargar_imagen_sin_errores(template_path)
        template_gris=cv2.cvtColor(template,cv2.COLOR_BGR2GRAY)
        # Convertir la imagen en escala de grises a una imagen binaria
        umbral_binaria = 127
        _, template_binaria = cv2.threshold(template_gris, umbral_binaria, 255, cv2.THRESH_BINARY)
        
        boton_mostrar_plantilla.config(state=tk.NORMAL)
        boton_cargar.config(state=tk.NORMAL)
        
        
def mostrar_plantilla_func():
    global template_path, mostrar_plantilla
    if template_path and mostrar_plantilla:
        # template = cv2.imread(template_path)
        template = cargar_imagen_sin_errores(template_path)
        template_gris = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        'Convertir la imagen en escala de grises a una imagen binaria'
        umbral_binaria = 127
        _, template_binaria = cv2.threshold(template_gris, umbral_binaria, 255, cv2.THRESH_BINARY)
        contornos, _ = cv2.findContours(template_binaria, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        sorted_contours = sorted(contornos, key=cv2.contourArea, reverse=True)
        template_contour = sorted_contours[0]  # Seleccionar el contorno más grande
        #......................................................................
        'Dibujar el contorno de la plantilla'
        template_con_contorno = template.copy()
        cv2.drawContours(template_con_contorno, [template_contour], -1, (0, 255, 0), 2)
        'Mostrar la plantilla con el contorno dibujado'
        imagen=ResizeWithAspectRatio(template_con_contorno,height=500)
        cv2.imshow("Template con Contorno", imagen)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def load_image():
    # global img, gray_img, threshold_img, photo, canvas, image_on_canvas
    global img, gray_img, photo, canvas, image_on_canvas
    global boton_actualizar
    global nombre_archivo_pieza, filepath, imagen_label
    global height, width, scale

    filepath = filedialog.askopenfilename(
        filetypes=[
            ("Image files", "*.png;*.jpg;*.jpeg;*.tiff;*.tif"),
            ("PNG files", "*.png"),
            ("JPG files", "*.jpg;*.jpeg"),
            ("TIFF files", "*.tiff;*.tif"),
            ("All files", "*.*")
        ]
    )
    if filepath:
        'Normaliza la ruta para evitar problemas con caracteres especiales'
        filepath = os.path.normpath(filepath)
        #......................................................................
        boton_mostrar_original.config(state=tk.NORMAL)
        btn_configuracion.config(state=tk.NORMAL)
        #......................................................................
        nombre_archivo_pieza = os.path.splitext(os.path.basename(filepath))[0]
        imagen_label.config(text=f"Imagen: {nombre_archivo_pieza}")  # Mostrar el nombre del archivo
        #......................................................................
        img = cargar_imagen_sin_errores(filepath)
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        #......................................................................
        'Obtener las dimensiones de la imagen cargada'
        height, width, channels = img.shape
        #......................................................................
        scale_width = CANVAS_WIDTH / width
        scale_height = CANVAS_HEIGHT / height
        scale = min(scale_width, scale_height) # Usar el factor más pequeño para mantener las proporciones
        #......................................................................
        boton_actualizar.config(state=tk.NORMAL)
        boton_model.config(state=tk.NORMAL)
        'Imagen inicial para mostrar'
        resized_img = resize_image(gray_img, int(width*scale), int(height*scale))
        threshold_pil = Image.fromarray(resized_img)
        photo = ImageTk.PhotoImage(image=threshold_pil)

        'Crear un canvas para mostrar la imagen'
        if canvas is None:
            'Crear nuevo'
            canvas_frame.pack(side=tk.TOP, padx=5, pady=5)
            canvas = tk.Canvas(canvas_frame, width=int(width*scale), height=int(height*scale)) 
            canvas.pack()
            image_on_canvas = canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        else:
            'Actualizar'
            canvas.itemconfig(image_on_canvas, image=photo)
            canvas.config(width=int(width*scale), height=int(height*scale))

def mostrar_original():

    if filepath:
        # original = cv2.imread(filepath)
        original = cargar_imagen_sin_errores(filepath)
        imagen=ResizeWithAspectRatio(original,height=500)
        cv2.imshow("Imagen original", imagen)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
def resize_image(image, max_width, max_height):
    height, width = image.shape[:2]
    scaling_factor = min(max_width / width, max_height / height)
    new_width = int(width * scaling_factor)
    new_height = int(height * scaling_factor)
    resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized_image

def guardar_configuracion(
        equaliz_var,
        bilateral_var,
        bilateral_tam,
        bilateral_sigma,
        blurr_var,
        method_var,
        manual_var,
        neighborhood_var,
        constant_var,
        canny_inf_var,
        canny_sup_var,
        canny_apert_var,
        canny_apert_valor_var,
        canny_gradL2_var,
        morf_close_var,
        morf_kernel,
        area_min_var,
        area_min_valor
        ):
    """Guarda las configuraciones actuales en un diccionario global."""
    configuracion['equaliz'] = equaliz_var.get()
    configuracion['bilateral'] = bilateral_var.get()
    configuracion['bilateral_tam'] = bilateral_tam.get()
    configuracion['bilateral_sigma'] = bilateral_sigma.get()
    configuracion['blurr'] = blurr_var.get()
    # configuracion['method'] = method_var.get()
    configuracion['manual'] = manual_var.get()
    configuracion['neighborhood'] = neighborhood_var.get()
    configuracion['constant'] = constant_var.get()
    configuracion['canny_inf'] = canny_inf_var.get()
    configuracion['canny_sup'] = canny_sup_var.get()
    configuracion['canny_apert'] = canny_apert_var.get()
    configuracion['valor_apert'] = canny_apert_valor_var.get()
    configuracion['gradiente_L2'] = canny_gradL2_var.get()
    configuracion['morf_close'] = morf_close_var.get()
    configuracion['morf_kernel'] = morf_kernel.get()
    configuracion['area_min'] = area_min_var.get()
    configuracion['area_min_valor'] = area_min_valor.get()
    
    metodo_str = method_var.get()
    if metodo_str == "Manual":
        configuracion['method'] = 0
    elif metodo_str == "Media":
        configuracion['method'] = 1
    elif metodo_str == "Gaussiano":
        configuracion['method'] = 2
    elif metodo_str == "Canny":
        configuracion['method'] = 3
    
    
def update_image():
    global img, threshold_img, canvas, photo
    global boton_dibujar
    global metodo, blurr_value,neighborhood_size,constant, eq
      
    'Imagen original (escala grises)'
    threshold_img = gray_img.copy()
    #..........................................................................
    'Filtros'
    if configuracion['equaliz'] == 1:
        threshold_img = cv2.equalizeHist(threshold_img, cv2.COLOR_BGR2GRAY)
    #..........................................................................
    if configuracion['bilateral'] == 1:
        threshold_img = cv2.bilateralFilter(threshold_img, d=configuracion['bilateral_tam'], sigmaColor=configuracion['bilateral_sigma'], sigmaSpace=configuracion['bilateral_sigma'])
    #..........................................................................
    kernel_size = max(1, configuracion['blurr'] if configuracion['blurr'] % 2 == 1 else configuracion['blurr'] + 1)
    # kernel positivo e impar
    threshold_img = cv2.GaussianBlur(threshold_img, (kernel_size, kernel_size), 0)
    #..........................................................................
    'Segmentacion'
    if configuracion['method'] == 0:
        limite=configuracion['manual']
        ret,threshold_img = cv2.threshold(threshold_img,limite,255,cv2.THRESH_BINARY)
        # .....................................................................
    elif configuracion['method'] == 1:
        # .....................................................................
        metodo = cv2.ADAPTIVE_THRESH_MEAN_C
        tamaño_vecindad = max(1, configuracion['neighborhood'] if configuracion['neighborhood'] % 2 == 1 else configuracion['neighborhood'] + 1)
        constante = configuracion['constant']
        # .....................................................................
        threshold_img = cv2.adaptiveThreshold(threshold_img, 255, metodo, cv2.THRESH_BINARY, tamaño_vecindad, constante)
    elif configuracion['method'] == 2:
        # .....................................................................
        metodo = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        tamaño_vecindad = max(1, configuracion['neighborhood'] if configuracion['neighborhood'] % 2 == 1 else configuracion['neighborhood'] + 1)
        constante = configuracion['constant']
        # .....................................................................
        threshold_img = cv2.adaptiveThreshold(threshold_img, 255, metodo, cv2.THRESH_BINARY, tamaño_vecindad, constante)
    elif configuracion['method'] == 3:
        # .....................................................................
        t_lower = configuracion['canny_inf']
        t_upper = configuracion['canny_sup']
        aperture_size = configuracion['valor_apert']
        L2Gradient = False
        if configuracion['gradiente_L2'] == 0:
            L2Gradient = True
        # .....................................................................
        if configuracion['canny_apert'] == 1:
            threshold_img = cv2.Canny(threshold_img, t_lower, t_upper, apertureSize = aperture_size ,L2gradient = L2Gradient)
        else:
            threshold_img = cv2.Canny(threshold_img, t_lower, t_upper, L2gradient = L2Gradient)
    #..........................................................................   
    'Operaciones morfologicas'
    if configuracion['morf_close'] == 1:
        tam_kernel = max(1, configuracion['close_kernel'] if configuracion['close_kernel'] % 2 == 1 else configuracion['close_kernel'] + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (tam_kernel, tam_kernel))
        threshold_img = cv2.morphologyEx(threshold_img, cv2.MORPH_CLOSE, kernel)
    #..........................................................................       
    resized_img = resize_image(threshold_img, int(width*scale), int(height*scale))
    threshold_pil = Image.fromarray(resized_img)
    photo = ImageTk.PhotoImage(image=threshold_pil)
    canvas.itemconfig(image_on_canvas, image=photo)
    #..........................................................................
    boton_dibujar.config(state=tk.NORMAL)

def apply_contours():
    global threshold_img, canvas, photo
    global boton_buscar

    if threshold_img is not None:
        # Encontrar contornos
        contours, _ = cv2.findContours(
            threshold_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # Dibujar contornos en la imagen original
        img_with_contours = cv2.cvtColor(threshold_img.copy(), cv2.COLOR_GRAY2BGR)
        cv2.drawContours(img_with_contours, contours, -1, (0, 255, 0), 2)
        #......................................................................
        # Redimensionar y mostrar
        resized_img = resize_image(img_with_contours, int(width*scale), int(height*scale))
        contours_pil = Image.fromarray(resized_img)
        photo = ImageTk.PhotoImage(image=contours_pil)
        canvas.itemconfig(image_on_canvas, image=photo)
        #......................................................................
        boton_buscar.config(state=tk.NORMAL)

def buscar_contorno(todos_contornos, template_binaria):
    """
    Comparar contornos con la plantilla (template) para encontrar el contorno 
    exterior de la pieza
    """
    global template_contour
    # Encontrar contorno del template   
    contornos, _ = cv2.findContours(template_binaria, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    sorted_contours = sorted(contornos, key=cv2.contourArea, reverse=True)
    template_contour = sorted_contours[0] # Seleccionar el contorno más grande
    
    min_match = 1000
    closest_contour = None

    for c in todos_contornos:
        umbral = 0 if configuracion['area_min'] == 0 else configuracion['area_min_valor']
        if cv2.contourArea(c) > umbral:  # Filtrar contornos pequeños
            match = cv2.matchShapes(template_contour, c, 1, 0.0)
            if match < min_match:
                min_match = match
                print(min_match)
                closest_contour = c
    # mejor_resultado = (1-min_match)*100
    mejor_resultado = min_match
    # closest_contour = max(todos_contornos, key=cv2.contourArea)
    # # sorted_contours = sorted(todos_contornos, key=cv2.contourArea, reverse=True)
    # # closest_contour = sorted_contours[0] # Seleccionar el contorno más grande
    # match = cv2.matchShapes(template_contour, closest_contour, 1, 0.0)
    # mejor_resultado = (1-match)*100
    
    return closest_contour, mejor_resultado

def apply_find_closest_contour():
    global threshold_img, template_binaria, canvas, photo, img_with_contour
    global contours, contorno_label
    global closest_contour, export_img
    global area_contorno

    if threshold_img is not None:
        'Encontrar contornos en la imagen principal'
        contours, _ = cv2.findContours(threshold_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        #......................................................................
        'Buscar el contorno más parecido'
        closest_contour, coincidencia = buscar_contorno(contours, template_binaria)
        #......................................................................
        'Dibujar el contorno más parecido'
        img_with_contour = cv2.cvtColor(threshold_img.copy(), cv2.COLOR_GRAY2BGR)
        #......................................................................
        if closest_contour is not None:
            ancho_contorno = max(2, int(max(height, width)/500))  # Asegura que el grosor mínimo sea 2
            # print("Contorno más parecido encontrado.")
            # contorno_label.config(text=f"Contorno identificado ({coincidencia:.2f}%)")
            contorno_label.config(text=f"Contorno identificado ({coincidencia:.4f})")
            cv2.drawContours(img_with_contour, [closest_contour], -1, (0, 255, 0), thickness=ancho_contorno)
            area_contorno = cv2.contourArea(closest_contour)
            print(f"area contorno binarizacion: {area_contorno}")
        else:
            # print("No se encontró un contorno parecido.")
            contorno_label.config(text="Sin coincidencias")
            return  # No actualizar la imagen si no hay un contorno válido
        #......................................................................
        # Redimensionar y mostrar
        export_img = img_with_contour.copy()
        resized_img = resize_image(img_with_contour, int(width*scale), int(height*scale))
        contours_pil = Image.fromarray(resized_img)
        photo = ImageTk.PhotoImage(image=contours_pil)
        canvas.itemconfig(image_on_canvas, image=photo)
        #......................................................................
        boton_exportar.config(state=tk.NORMAL)
        # boton_model.config(state=tk.NORMAL)
        boton_filtrar.config(state=tk.NORMAL)
        
def export_image():
    global ruta_exportada
    
    carpeta_resultados = './Resultados'
    # Crear la carpeta si no existe
    os.makedirs(carpeta_resultados, exist_ok=True)
    
    'Obtener el timestamp actual con formato personalizado'
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_exportar = nombre_archivo_pieza+'_'+str(timestamp)  
    # nombre_exportar = nombre_archivo_pieza+'_b'+str(blurr_value)+'_'+eq+'_'+metodo+'_'+str(neighborhood_size)+'_'+str(constant)
    ruta_exportada = os.path.join('Resultados', nombre_exportar+'.png')
   
    if img_with_contour is not None:
        'Texto resumen'
        altura, anchura = img_with_contour.shape[:2]
        altura = int(np.round(altura / 2.5))
        # if altura<500:
        #     altura = 500
        altura = 560
        recuadro = np.ones((altura, anchura, 3), dtype=np.uint8) * 255  # Imagen en blanco con la misma anchura
        #......................................................................
        info_eq = 'NO' if configuracion['equaliz'] == 0 else 'SI'
        info_bilateral = 'NO' if configuracion['bilateral'] == 0 else 'SI'
        # info_metodo = {0: 'MEAN', 1: 'GAUSSIAN', 2: 'CANNY'}.get(configuracion.get('method', 0), 'DESCONOCIDO')
        info_metodo = {0: 'MANUAL', 1: 'MEAN', 2: 'GAUSSIAN', 3: 'CANNY'}.get(configuracion.get('method', 0), 'DESCONOCIDO')
        # info_metodo = 'MEAN' if configuracion['method'] == 0 else 'GAUSSIAN'
        info_area = 'NO' if configuracion['area_min'] == 0 else 'SI'
        #......................................................................
        texto_lineas = [
            'FILTROS',
            f"Equalizar: {info_eq}",
            f"Bilateral: {info_bilateral}" if info_bilateral == 'NO' else f"Bilateral: {info_bilateral} ({configuracion['bilateral_tam']}, {configuracion['bilateral_sigma']})",
            "Blurr: NO" if configuracion['blurr'] == 1 else f"Blurr: {configuracion['blurr']}",
            '',
            'SEGMENTACION',
            f"Metodo: {info_metodo}",
        ]
        if info_metodo == 'MANUAL':
            texto_lineas.extend([
                f"Umbral intensidad: {configuracion['manual']}",
            ])
        elif info_metodo == 'CANNY':
            texto_lineas.extend([
                f"Tolerancia inferior: {configuracion['canny_inf']}",
                f"Tolerancia superior: {configuracion['canny_sup']}",
                f"Apertura: {configuracion['valor_apert']}",
                "Gradiente L2: NO" if configuracion['gradiente_L2'] == 0 else "Gradiente L2: SI",
            ])
        else:
            texto_lineas.extend([
                f"Vecindad: {configuracion['neighborhood']}",
                f"Constante: {configuracion['constant']}",
            ])
        texto_lineas.extend([
            '',
            'OPERACIONES MORFOLOGICAS',
            "Close: NO" if configuracion['morf_close'] == 0 else "Close: SI" + 
            (f"  (Kernel: {configuracion['close_kernel']})" if configuracion['morf_close'] == 1 else "")
        ])
        texto_lineas.extend([
            '',
            'DETECCION',
            f"Area minima: {info_area}" +
            (f" ({configuracion['area_min_valor']} px2)" if info_area != 'NO' else "")
        ])
        #......................................................................
        'Fuente y color'
        font = cv2.FONT_HERSHEY_SIMPLEX
        color = (0, 0, 0)  # Negro
        y_offset = 30  # Distancia entre líneas
        #......................................................................
        'Escribir cada línea de texto en la imagen'
        for i, linea in enumerate(texto_lineas):
            cv2.putText(recuadro, linea, (10, y_offset + i * 30), font, 0.8, color, 2, cv2.LINE_AA)
        
        #......................................................................
        'Concatenar la imagen original con el recuadro'
        export_img = np.vstack((recuadro, img_with_contour))
        
        # Guardar la imagen concatenada
        if cv2.imwrite(ruta_exportada, export_img):
            print(f"Imagen exportada correctamente a {ruta_exportada}")
        else:
            print("Error: No se pudo guardar la imagen.")

# black= np.full((height,width, 3),255, dtype=np.uint8)
# blanco=[255,255,255]  # relleno color blanco
# rebabas_blanco = cv2.drawContours(black.copy(), [closest_contour], -1, [0,0,0], thickness=-1)
# # Invertir la imagen para que todo fuera del contorno sea blanco
# rebabas_blanco_invertido = cv2.bitwise_not(rebabas_blanco)
# # Usar la máscara invertida para rellenar el resto de la imagen (el fondo se pondrá blanco)
# fondo_blanco = cv2.bitwise_and(black, rebabas_blanco_invertido)
# sin_rebabas = fondo_blanco.copy()
# kernel_size = max(1, filtros['apertura'] if filtros['apertura'] % 2 == 1 else filtros['apertura'] + 1)
# kernel_size = 10
# kernelsize=(kernel_size,kernel_size)
# kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernelsize) #{cv2.MORPH_RECT: elemento estructural rectangular}
# # sin_rebabas = cv2.morphologyEx(sin_rebabas, cv2.MORPH_OPEN, kernel) #{cv2.MORPH_OPEN: apertura}
# sin_rebabas = cv2.morphologyEx(sin_rebabas, cv2.MORPH_CLOSE, kernel) #{cv2.MORPH_OPEN: apertura}
# #..........................................................................
# sin_rebabas_gray = cv2.cvtColor(sin_rebabas, cv2.COLOR_BGR2GRAY)
# cv2.imshow('Rebabas identificadas',ResizeWithAspectRatio(rebabas_blanco,height=(500)))
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# contours, _ = cv2.findContours(sin_rebabas_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# # contorno_sinreb, coincidencia = buscar_contorno(contours, template_binaria)
# sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
# contorno_sinreb = sorted_contours[0] # Seleccionar el contorno más grande

# black= np.full((height,width, 3),0, dtype=np.uint8)
# rebabas_blanco = cv2.drawContours(black.copy(), [closest_contour], -1, [0,0,255], thickness=1)
# rebabas_blanco = cv2.drawContours(rebabas_blanco, [contorno_sinreb], -1, [0,255,255], thickness=1)
# cv2.imshow('Rebabas identificadas',ResizeWithAspectRatio(rebabas_blanco,height=(500)))
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# 'Imagen: rebabas en rojo sobre foto de la pieza en escala grises'
# img_modificada = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
# color_rojo=(0,0,255)
# # color_blanco=(255,255,255)
# #..........................................................................
# # Crear imágenes en blanco (con el fondo negro)
# mask_closest_contour = np.zeros_like(gray_img, dtype=np.uint8)
# mask_contorno_sinreb = np.zeros_like(gray_img, dtype=np.uint8)
# # Dibujar los contornos en las máscaras
# cv2.drawContours(mask_closest_contour, [closest_contour], -1, 255, thickness=-1)  # Rellenar closest_contour
# cv2.drawContours(mask_contorno_sinreb, [contorno_sinreb], -1, 255, thickness=-1)  # Rellenar contorno_sinreb
# # Calcular la diferencia entre las dos máscaras: solo el área de closest_contour que no está en contorno_sinreb
# difference = cv2.bitwise_and(mask_contorno_sinreb, cv2.bitwise_not(mask_closest_contour))
# # Convertir la diferencia en una imagen de contorno para dibujar
# contours_difference, _ = cv2.findContours(difference, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# # Dibujar la diferencia en rojo sobre la imagen original
# imagen = cv2.drawContours(img_modificada, contours_difference, -1, color_rojo, thickness=-1)
# cv2.imshow('Rebabas identificadas',ResizeWithAspectRatio(imagen,height=(500)))
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# fondo= np.full((height,width, 3),0, dtype=np.uint8)
# blanco=[255,255,255]  # relleno color blanco
# kernel_size = max(1, filtros['apertura'] if filtros['apertura'] % 2 == 1 else filtros['apertura'] + 1)
# kernel_size = 15
# kernelsize=(kernel_size,kernel_size)
# kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernelsize) #{cv2.MORPH_RECT: elemento estructural rectangular}
# 'Imagen de contorno relleno de blanco CON REBABAS - FONDO NEGRO'
# todos_contornos=-1   # (solo hay un unico contorno en esa variable, contorno exterior con rebabas)
# rebabas_blanco=cv2.drawContours(fondo, [closest_contour],todos_contornos,blanco,thickness=-1) #{thickness=-1}: Relleno del interior del contorno
# rebabas_blanco = cv2.cvtColor(rebabas_blanco, cv2.COLOR_BGR2GRAY)
# cv2.imshow('Rebabas blanco',ResizeWithAspectRatio(rebabas_blanco,height=(500)))
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# sin_rebabas = rebabas_blanco.copy()
# sin_rebabas = cv2.morphologyEx(sin_rebabas, cv2.MORPH_OPEN, kernel) #{cv2.MORPH_OPEN: apertura}
# contours, _ = cv2.findContours(sin_rebabas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# 'Obtener CONTORNO SIN REBABAS'
# # contorno_sinreb, coincidencia = buscar_contorno(contours, template_binaria)
# sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
# contorno_sinreb = sorted_contours[0] # Seleccionar el contorno más grande


# black= np.full((height,width, 3),0, dtype=np.uint8)
# rebabas_blanco = cv2.drawContours(black.copy(), [closest_contour], -1, [0,0,255], thickness=1)
# rebabas_blanco = cv2.drawContours(rebabas_blanco, [contorno_sinreb], -1, [0,255,255], thickness=1)
# cv2.imshow('Rebabas identificadas',ResizeWithAspectRatio(rebabas_blanco,height=(500)))
# cv2.waitKey(0)
# cv2.destroyAllWindows()
# '''
# ***************************************************************************
#                         IMAGEN PREVISUALIZADA
#     rebabas en rojo sobre foto de la pieza en escala grises
# ***************************************************************************
# '''
# img_modificada = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
# color_rojo=(0,0,255)
# # color_blanco=(255,255,255)
# #..........................................................................
# 'Crear imágenes en blanco (con el fondo negro)'
# mask_closest_contour = np.zeros_like(gray_img, dtype=np.uint8)
# mask_contorno_sinreb = np.zeros_like(gray_img, dtype=np.uint8)
# # Dibujar los contornos en las máscaras
# cv2.drawContours(mask_closest_contour, [closest_contour], -1, 255, thickness=-1)  # Rellenar closest_contour
# cv2.drawContours(mask_contorno_sinreb, [contorno_sinreb], -1, 255, thickness=-1)  # Rellenar contorno_sinreb
# #..........................................................................
# if filtros['interior'] == 1:
#     difference = cv2.bitwise_and(mask_contorno_sinreb, cv2.bitwise_not(mask_closest_contour))
# else:
#     'solo el área de closest_contour que no está en contorno_sinreb'
#     difference = cv2.bitwise_and(mask_closest_contour, cv2.bitwise_not(mask_contorno_sinreb))
# #..........................................................................
# 'Convertir la diferencia en una imagen de contorno para dibujar'
# contours_difference, _ = cv2.findContours(difference, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# 'Dibujar la diferencia en rojo sobre la imagen original'
# cv2.drawContours(img_modificada, contours_difference, -1, color_rojo, thickness=-1)
# # cv2.drawContours(img_modificada, [closest_contour], -1, (0, 255, 0), thickness=1)
# cv2.imshow('Rebabas identificadas',ResizeWithAspectRatio(img_modificada,height=(500)))
# cv2.waitKey(0)
# cv2.destroyAllWindows()

def actualizar_previsualizacion_rebabas(filtros, label_previsualizacion, ancho_prev, altura_prev):
    
    black= np.full((height,width, 3),255, dtype=np.uint8)
    fondo= np.full((height,width, 3),0, dtype=np.uint8) # negro
    # blanco=[255,255,255]  # relleno color blanco
    kernel_size = max(1, filtros['apertura'] if filtros['apertura'] % 2 == 1 else filtros['apertura'] + 1)
    kernelsize=(kernel_size,kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernelsize) #{cv2.MORPH_RECT: elemento estructural rectangular}
    
    if filtros['interior'] == 1:
        'Todo blanco salvo el interior del contorno'
        # Dibujar el contorno en blanco, sin rellenar el interior (thickness=1 para solo dibujar el contorno)
        rebabas_blanco = cv2.drawContours(black.copy(), [closest_contour], -1, [0,0,0], thickness=-1)
        # Invertir la imagen para que todo fuera del contorno sea blanco
        rebabas_blanco_invertido = cv2.bitwise_not(rebabas_blanco)
        # Usar la máscara invertida para rellenar el resto de la imagen (el fondo se pondrá blanco)
        fondo_blanco = cv2.bitwise_and(black, rebabas_blanco_invertido)
        sin_rebabas = fondo_blanco.copy()
        sin_rebabas = cv2.morphologyEx(sin_rebabas, cv2.MORPH_CLOSE, kernel)
        sin_rebabas_gray = cv2.cvtColor(sin_rebabas, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(sin_rebabas_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    else:
        'Imagen de contorno relleno de blanco CON REBABAS - FONDO NEGRO'
        todos_contornos=-1   # (solo hay un unico contorno en esa variable, contorno exterior con rebabas)
        rebabas_blanco=cv2.drawContours(fondo, [closest_contour],todos_contornos,(255,255,255),thickness=-1) #{thickness=-1}: Relleno del interior del contorno
        rebabas_blanco = cv2.cvtColor(rebabas_blanco, cv2.COLOR_BGR2GRAY)
        sin_rebabas = rebabas_blanco.copy()
        sin_rebabas = cv2.morphologyEx(sin_rebabas, cv2.MORPH_OPEN, kernel) #{cv2.MORPH_OPEN: apertura}
        contours, _ = cv2.findContours(sin_rebabas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #..........................................................................
    'Obtener CONTORNO SIN REBABAS'
    # contorno_sinreb, coincidencia = buscar_contorno(contours, template_binaria)
    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
    contorno_sinreb = sorted_contours[0] # Seleccionar el contorno más grande
    '''
    ***************************************************************************
                            IMAGEN PREVISUALIZADA
        rebabas en rojo sobre foto de la pieza en escala grises
    ***************************************************************************
    '''
    img_modificada = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    color_rojo=(0,0,255)
    # color_blanco=(255,255,255)
    #..........................................................................
    'Crear imágenes en blanco (con el fondo negro)'
    mask_closest_contour = np.zeros_like(gray_img, dtype=np.uint8)
    mask_contorno_sinreb = np.zeros_like(gray_img, dtype=np.uint8)
    # Dibujar los contornos en las máscaras
    cv2.drawContours(mask_closest_contour, [closest_contour], -1, 255, thickness=-1)  # Rellenar closest_contour
    cv2.drawContours(mask_contorno_sinreb, [contorno_sinreb], -1, 255, thickness=-1)  # Rellenar contorno_sinreb
    #..........................................................................
    if filtros['interior'] == 1:
        difference = cv2.bitwise_and(mask_contorno_sinreb, cv2.bitwise_not(mask_closest_contour))
    else:
        'solo el área de closest_contour que no está en contorno_sinreb'
        difference = cv2.bitwise_and(mask_closest_contour, cv2.bitwise_not(mask_contorno_sinreb))
    #..........................................................................
    'Convertir la diferencia en una imagen de contorno para dibujar'
    contours_difference, _ = cv2.findContours(difference, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    'Dibujar la diferencia en rojo sobre la imagen original'
    cv2.drawContours(img_modificada, [closest_contour], -1, (0, 255, 0), thickness=1)
    cv2.drawContours(img_modificada, contours_difference, -1, color_rojo, thickness=-1)
    #..........................................................................
    'Redimensionar la imagen para previsualizarla'
    img_modificada_resized = cv2.resize(img_modificada, (ancho_prev, altura_prev))
    'Convertir a formato que Tkinter pueda mostrar'
    img_pil = Image.fromarray(cv2.cvtColor(img_modificada_resized, cv2.COLOR_BGR2RGB))
    img_tk = ImageTk.PhotoImage(img_pil)
    'Actualizar el label con la imagen previsualizada'
    label_previsualizacion.config(image=img_tk)
    label_previsualizacion.image = img_tk
    
def abrir_vent_rebabas():
    config_window = Toplevel(root)
    config_window.title("Filtrado de rebabas")
    # config_window.geometry("1300x700")
    config_window.state('zoomed')  # Maximiza la ventana en Windows
    # .........................................................................
    'Mostrar la imagen previsualizada'
    Label(config_window, text="REBABAS IDENTIFICADAS:", font=("Arial", 14, "bold")).grid(
        row=0, column=11, columnspan=3, pady=10)
    label_previsualizacion = Label(config_window)
    label_previsualizacion.grid(
        row=1, column=11, rowspan=10, padx=10, pady=10)
    # .........................................................................
    'Llamar a la función para actualizar la previsualización'
    actualizar_previsualizacion_rebabas(filtros, label_previsualizacion, int((width*scale)/1.0), int((height*scale)/1.0))
    '''
    ***************************************************************************
                                APERTURA
    ***************************************************************************
    '''
    interior_var = IntVar(value=filtros['interior'])
    apertura_var = IntVar(value=filtros['apertura'])
    Label(config_window, text="Operaciones morf.:", font=("Arial", 12, "bold")).grid(
        row=1, column=0, columnspan=3, pady=10)
    'Contonro interior'
    Label(config_window, text="Interior:").grid(
        row=2, column=0, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="No", variable=interior_var, value=0).grid(
        row=2, column=1, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="Sí", variable=interior_var, value=1).grid(
        row=2, column=2, padx=5, pady=5, sticky=tk.W)
    'Apertura'
    Label(config_window, text="Apertura:").grid(
        row=3, column=0, padx=5, pady=5, sticky=tk.W)
    area_entry = Entry(config_window, textvariable=apertura_var, width=10)
    area_entry.grid(
        row=3, column=1, padx=5, pady=5)
    Scale(config_window, from_=1, to=155, resolution=1, orient=HORIZONTAL, variable=apertura_var).grid(
        row=3, column=2, padx=5, pady=5, sticky=tk.W)
    # .........................................................................
    def actualizar_parametros_filtrado():
        from tkinter import TclError
        # .....................................................................
        filtros['interior'] = int(interior_var.get())
        try:
            filtros['apertura'] = int(apertura_var.get())
        except TclError:
            pass  # Ignorar si el valor es inválido
        # .....................................................................
        'Actualizar la previsualización'
        actualizar_previsualizacion_rebabas(filtros, label_previsualizacion, int((width*scale)/1.0), int((height*scale)/1.0))
    # .........................................................................    
    apertura_var.trace("w", lambda *args: actualizar_parametros_filtrado())
    interior_var.trace("w", lambda *args: actualizar_parametros_filtrado())
    
    
def actualizar_previsualizacion(configuracion, visualizacion, label_previsualizacion, ancho_prev, altura_prev):

    'Imagen original (escala grises)'
    img_modificada = gray_img.copy()
    #..........................................................................
    'Filtros'
    if configuracion['equaliz'] == 1:
        img_modificada = cv2.equalizeHist(img_modificada, cv2.COLOR_BGR2GRAY)
    #..........................................................................
    if configuracion['bilateral'] == 1:
        img_modificada = cv2.bilateralFilter(img_modificada, d=configuracion['bilateral_tam'], sigmaColor=configuracion['bilateral_sigma'], sigmaSpace=configuracion['bilateral_sigma'])
    #..........................................................................
    kernel_size = max(1, configuracion['blurr'] if configuracion['blurr'] % 2 == 1 else configuracion['blurr'] + 1)
    # kernel positivo e impar
    img_modificada = cv2.GaussianBlur(img_modificada, (kernel_size, kernel_size), 0)
    #..........................................................................
    'Segmentacion'
    
    if configuracion['method'] == 0:
        limite=configuracion['manual']
        ret,img_modificada = cv2.threshold(img_modificada,limite,255,cv2.THRESH_BINARY)
        # .....................................................................
    elif configuracion['method'] == 1:
        # .....................................................................
        metodo = cv2.ADAPTIVE_THRESH_MEAN_C
        tamaño_vecindad = max(1, configuracion['neighborhood'] if configuracion['neighborhood'] % 2 == 1 else configuracion['neighborhood'] + 1)
        constante = configuracion['constant']
        # .....................................................................
        img_modificada = cv2.adaptiveThreshold(img_modificada, 255, metodo, cv2.THRESH_BINARY, tamaño_vecindad, constante)
    elif configuracion['method'] == 2:
        # .....................................................................
        metodo = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        tamaño_vecindad = max(1, configuracion['neighborhood'] if configuracion['neighborhood'] % 2 == 1 else configuracion['neighborhood'] + 1)
        constante = configuracion['constant']
        # .....................................................................
        img_modificada = cv2.adaptiveThreshold(img_modificada, 255, metodo, cv2.THRESH_BINARY, tamaño_vecindad, constante)
    elif configuracion['method'] == 3:
        # .....................................................................
        t_lower = configuracion['canny_inf']
        t_upper = configuracion['canny_sup']
        aperture_size = configuracion['valor_apert']
        L2Gradient = False
        if configuracion['gradiente_L2'] == 0:
            L2Gradient = True
        # .....................................................................
        if configuracion['canny_apert'] == 1:
            img_modificada = cv2.Canny(img_modificada, t_lower, t_upper, apertureSize = aperture_size ,L2gradient = L2Gradient)
        else:
            img_modificada = cv2.Canny(img_modificada, t_lower, t_upper, L2gradient = L2Gradient)
        # .....................................................................
    
    'Operaciones morfologicas'
    if configuracion['morf_close'] == 1:
        tam_kernel = max(1, configuracion['close_kernel'] if configuracion['close_kernel'] % 2 == 1 else configuracion['close_kernel'] + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (tam_kernel, tam_kernel))
        img_modificada = cv2.morphologyEx(img_modificada, cv2.MORPH_CLOSE, kernel)
    # metodo = cv2.ADAPTIVE_THRESH_MEAN_C if configuracion['method'] == 0 else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    # tamaño_vecindad = max(1, configuracion['neighborhood'] if configuracion['neighborhood'] % 2 == 1 else configuracion['neighborhood'] + 1)
    # constante = configuracion['constant']
    # # RESULTADO ...............................................................
    # img_modificada = cv2.adaptiveThreshold(img_modificada, 255, metodo, cv2.THRESH_BINARY, tamaño_vecindad, constante)
    
    'Mostrar bordes'
    if visualizacion['todos_bordes'] == 1 or visualizacion['borde_detectado'] ==1:
        contours, _ = cv2.findContours(img_modificada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Convertir a BGR para dibujar contornos en color
        img_color = cv2.cvtColor(img_modificada, cv2.COLOR_GRAY2BGR)
        if visualizacion['borde_detectado'] == 1:
            'Mostrar solo el detectado'
            ancho_contorno = max(2, int(max(height, width)/500))  # Asegura que el grosor mínimo sea 2
            try:
                closest_contour, coincidencia = buscar_contorno(contours, template_binaria)
                if closest_contour is not None:
                    cv2.drawContours(img_color, [closest_contour], -1, (0, 255, 0), thickness=ancho_contorno)
                else:
                    # print("No hay contornos disponibles.")
                    pass
            except Exception as e:
                print(f"Ocurrió un error al buscar el contorno: {e}")
        # .....................................................................        
        else:
            'Mostrar todos los contornos'
            cv2.drawContours(img_color, contours, -1, (0, 255, 0), 2)
        img_modificada = img_color  # Actualizar la imagen con los contornos
    #..........................................................................
    'Redimensionar la imagen para previsualizarla'
    img_modificada_resized = cv2.resize(img_modificada, (ancho_prev, altura_prev))
    'Convertir a formato que Tkinter pueda mostrar'
    img_pil = Image.fromarray(cv2.cvtColor(img_modificada_resized, cv2.COLOR_BGR2RGB))
    img_tk = ImageTk.PhotoImage(img_pil)
    'Actualizar el label con la imagen previsualizada'
    label_previsualizacion.config(image=img_tk)
    label_previsualizacion.image = img_tk
    
def abrir_configuracion():
    config_window = Toplevel(root)
    config_window.title("Configuración de filtros y parámetros")
    # config_window.geometry("1300x700")
    config_window.state('zoomed')  # Maximiza la ventana en Windows
    # .........................................................................
    'Mostrar la imagen previsualizada'
    Label(config_window, text="PREVISUALIZACION:", font=("Arial", 14, "bold")).grid(
        row=0, column=11, columnspan=3, pady=10)
    label_previsualizacion = Label(config_window)
    label_previsualizacion.grid(
        row=1, column=11, rowspan=10, padx=10, pady=10)
    # .........................................................................
    'Llamar a la función para actualizar la previsualización'
    actualizar_previsualizacion(configuracion, visualizacion, label_previsualizacion, int((width*scale)/1.5), int((height*scale)/1.5))
    '''
    ***************************************************************************
                                FILTROS
    ***************************************************************************
    '''
    equaliz_var = IntVar(value=configuracion['equaliz'])
    bilateral_var = IntVar(value=configuracion['bilateral'])
    bilateral_tam = tk.IntVar(value=configuracion.get('bilateral_tam', 15))
    bilateral_sigma = tk.IntVar(value=configuracion.get('bilateral_sigma', 75))
    blurr_var = tk.IntVar(value=configuracion['blurr'])
    # .........................................................................
    def toggle_bilateral(bilateral_var):
        if bilateral_var.get() == 1:
            mostrar_widget_bilateral("show")
        else:
            mostrar_widget_bilateral("hide")

    def mostrar_widget_bilateral(action):
        """Mostrar u ocultar los widgets relacionados con el filtro bilateral."""
        if action == "show":
            # .................................................................
            'Crear widgets solo si no existen'
            if not hasattr(toggle_bilateral, "tam_widgets"):
                toggle_bilateral.tam_widgets = {
                    "label": Label(config_window, text="Tamaño:"),
                    "entry": Entry(config_window, textvariable=bilateral_tam, width=10),
                    "scale": Scale(config_window, from_=1, to=55, resolution=1, orient=tk.HORIZONTAL, variable=bilateral_tam)
                }
            if not hasattr(toggle_bilateral, "sigma_widgets"):
                toggle_bilateral.sigma_widgets = {
                    "label": Label(config_window, text="Sigma:"),
                    "entry": Entry(config_window, textvariable=bilateral_sigma, width=10),
                    "scale": Scale(config_window, from_=1, to=105, resolution=1, orient=tk.HORIZONTAL, variable=bilateral_sigma)
                }
            # .................................................................
            'Restaurar widgets si están ocultos'
            for widget_name, widget in toggle_bilateral.tam_widgets.items():
                widget.grid(row=3, column=["label", "entry", "scale"].index(widget_name), padx=5, pady=5, sticky=tk.W)
            for widget_name, widget in toggle_bilateral.sigma_widgets.items():
                widget.grid(row=4, column=["label", "entry", "scale"].index(widget_name), padx=5, pady=5, sticky=tk.W)
        elif action == "hide":
            'Ocultar widgets (pero mantener las referencias)'
            for widget_group in (toggle_bilateral.tam_widgets, toggle_bilateral.sigma_widgets):
                for widget in widget_group.values():
                    widget.grid_forget()
    # .........................................................................            
    Label(config_window, text="FILTROS:", font=("Arial", 12, "bold")).grid(
        row=0, column=0, columnspan=3, pady=10)
    # .........................................................................
    'Equalizar'
    Label(config_window, text="Equalizar:").grid(
        row=1, column=0, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="No", variable=equaliz_var, value=0).grid(
        row=1, column=1, padx=5, pady=5)
    Radiobutton(config_window, text="Sí", variable=equaliz_var, value=1).grid(
        row=1, column=2, padx=5, pady=5)
    # .........................................................................
    'Filtro bilateral'
    if bilateral_var.get() == 1:
        mostrar_widget_bilateral("show") # Mostrar configuracion actualizada previa
    # .........................................................................
    Label(config_window, text="Filtro bilateral:").grid(
        row=2, column=0, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="No", variable=bilateral_var, value=0, command=lambda: toggle_bilateral(bilateral_var)).grid(
        row=2, column=1, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="Sí", variable=bilateral_var, value=1, command=lambda: toggle_bilateral(bilateral_var)).grid(
        row=2, column=2, padx=5, pady=5, sticky=tk.W)
    'Blurr'
    Label(config_window, text="Blurr:").grid(
        row=5, column=0, padx=5, pady=5, sticky=tk.W)
    area_entry = Entry(config_window, textvariable=blurr_var, width=10)
    area_entry.grid(
        row=5, column=1, padx=5, pady=5)
    Scale(config_window, from_=1, to=55, resolution=1, orient=HORIZONTAL, variable=blurr_var).grid(
        row=5, column=2, padx=5, pady=5, sticky=tk.W)
    '''
    ***************************************************************************
                                PARAMETROS SEGMENTACION
    ***************************************************************************
    '''
    options = ["Manual", "Media", "Gaussiano", "Canny"] # Menu desplegable
    method_var = StringVar(value=options[configuracion['method']])
    # .........................................................................
    manual_var = IntVar(value=configuracion['manual'])
    neighborhood_var = IntVar(value=configuracion['neighborhood'])
    constant_var = IntVar(value=configuracion['constant'])
    canny_inf_var = tk.IntVar(value=configuracion['canny_inf'])
    canny_sup_var = tk.IntVar(value=configuracion['canny_sup'])
    canny_apert_var = tk.IntVar(value=configuracion['canny_apert'])
    canny_apert_valor_var = tk.IntVar(value=configuracion['valor_apert'])
    canny_gradL2_var = tk.IntVar(value=configuracion['gradiente_L2'])
    # .........................................................................
    def mostrar_opciones_apertura():
        'Mostrar/Ocultar barra con opciones para modificar la apertura (canny)'
        if canny_apert_var.get() == 1:  # Si 'Sí' está seleccionado
            # Mostrar los campos 'mostrar_valor' y 'mostrar_escala' si no están ya creados
            if not hasattr(mostrar_opciones_apertura, "mostrar_valor"):
                mostrar_opciones_apertura.mostrar_valor = tk.Entry(config_window, textvariable=canny_apert_valor_var, width=10)
                mostrar_opciones_apertura.mostrar_valor.grid(row=11, column=3, padx=5, pady=5)
    
            if not hasattr(mostrar_opciones_apertura, "mostrar_escala"):
                mostrar_opciones_apertura.mostrar_escala = tk.Scale(config_window, from_=3, to=7, resolution=1, orient=tk.HORIZONTAL, variable=canny_apert_valor_var)
                mostrar_opciones_apertura.mostrar_escala.grid(row=11, column=4, padx=5, pady=5, sticky=tk.W)
        else:
            # Ocultar los campos 'mostrar_valor' y 'mostrar_escala'
            if hasattr(mostrar_opciones_apertura, "mostrar_valor"):
                mostrar_opciones_apertura.mostrar_valor.grid_forget()
                del mostrar_opciones_apertura.mostrar_valor
    
            if hasattr(mostrar_opciones_apertura, "mostrar_escala"):
                mostrar_opciones_apertura.mostrar_escala.grid_forget()
                del mostrar_opciones_apertura.mostrar_escala
    # .........................................................................
    def update_additional_config():
        'Función para actualizar la configuración adicional'
        if method_var.get() == "Manual":
            'Eliminar widgets previos'
            for widget in config_window.grid_slaves():
                if int(widget.grid_info()["row"]) in [9, 10, 11, 12]:
                    widget.grid_forget()
            # .................................................................
            'Umbral intensidad'
            Label(config_window, text="Limite:").grid(
                row=9, column=0, padx=5, pady=5, sticky=tk.W)
            area_entry = Entry(config_window, textvariable=manual_var, width=10)
            area_entry.grid(
                row=9, column=1, padx=5, pady=5)
            scale = Scale(config_window, from_=1, to=255, orient=HORIZONTAL, variable=manual_var,length=250)
            scale.grid(
                row=9, column=2, padx=5, pady=5, sticky=tk.W)
            
        if method_var.get() == "Canny":
            'Eliminar widgets previos'
            for widget in config_window.grid_slaves():
                if int(widget.grid_info()["row"]) in [9, 10, 11, 12]:
                    widget.grid_forget()
            # .................................................................
            'Tolerancia inferior'
            Label(config_window, text="Tol. inferior:").grid(
                row=9, column=0, padx=5, pady=5, sticky=tk.W)
            area_entry = Entry(config_window, textvariable=canny_inf_var, width=10)
            area_entry.grid(
                row=9, column=1, padx=5, pady=5)
            scale = Scale(config_window, from_=1, to=255, orient=HORIZONTAL, variable=canny_inf_var,length=250)
            scale.grid(
                row=9, column=2, padx=5, pady=5, sticky=tk.W)
            # .................................................................
            'Tolerancia superior'
            Label(config_window, text="Tol. superior:").grid(
                row=10, column=0, padx=5, pady=5, sticky=tk.W)
            area_entry = Entry(config_window, textvariable=canny_sup_var, width=10)
            area_entry.grid(
                row=10, column=1, padx=5, pady=5)
            scale = Scale(config_window, from_=1, to=255, orient=HORIZONTAL, variable=canny_sup_var,length=250)
            scale.grid(
                row=10, column=2, padx=5, pady=5, sticky=tk.W)
            # .................................................................
            'Modificar apertura (opcional)'
            Label(config_window, text="Modificar apertura:").grid(
                row=11, column=0, padx=5, pady=5, sticky=tk.W)
            Radiobutton(config_window, text="No", variable=canny_apert_var, value=0, command=mostrar_opciones_apertura).grid(
                row=11, column=1, padx=5, pady=5)
            Radiobutton(config_window, text="Sí", variable=canny_apert_var, value=1, command=mostrar_opciones_apertura).grid(
                row=11, column=2, padx=5, pady=5)
            # .................................................................
            'Usar gradiente L2 (opcional)'
            # canny2_var = tk.IntVar(value=0)
            Label(config_window, text="Usar gradiente L2:").grid(
                row=12, column=0, padx=5, pady=5, sticky=tk.W)
            Radiobutton(config_window, text="No", variable=canny_gradL2_var, value=0).grid(
                row=12, column=1, padx=5, pady=5)
            Radiobutton(config_window, text="Sí", variable=canny_gradL2_var, value=1).grid(
                row=12, column=2, padx=5, pady=5)
        # .....................................................................
        if method_var.get() in ["Media", "Gaussiano"]:
            'Eliminar widgets previos'
            for widget in config_window.grid_slaves():
                if int(widget.grid_info()["row"]) in [9, 10, 11, 12]:
                    widget.grid_forget()
            'Tamaño de vecindad'
            # neighborhood_var = tk.IntVar(value=configuracion['neighborhood'])
            Label(config_window, text="Tamaño de vecindad:").grid(
                row=9, column=0, padx=5, pady=5, sticky=tk.W)
            area_entry = Entry(config_window, textvariable=neighborhood_var, width=10)
            area_entry.grid(
                row=9, column=1, padx=5, pady=5)
            scale = Scale(config_window, from_=3, to=555, resolution=1, orient=HORIZONTAL, variable=neighborhood_var,length=250)
            scale.grid(
                row=9, column=2, padx=5, pady=5, sticky=tk.W)
            'Constante para el calculo'
            # constant_var = tk.IntVar(value=configuracion['constant'])
            Label(config_window, text="Valor constante:").grid(
                row=10, column=0, padx=5, pady=5, sticky=tk.W)
            area_entry = Entry(config_window, textvariable=constant_var, width=10)
            area_entry.grid(
                row=10, column=1, padx=5, pady=5)
            Scale(config_window, from_=-50, to=50, orient=HORIZONTAL, variable=constant_var).grid(
                row=10, column=2, padx=5, pady=5, sticky=tk.W)
            Label(config_window, text=" ").grid(
                row=11, column=0, padx=5, pady=5, sticky=tk.W)
            Label(config_window, text=" ").grid(
                row=12, column=0, padx=5, pady=5, sticky=tk.W)           
    # .........................................................................
    Label(config_window, text="PARÁMETROS SEGMENTACION:", font=("Arial", 12, "bold")).grid(
        row=7, column=0, columnspan=3, pady=10)
    # .........................................................................
    'Binarizacion adaptativa local'
    Label(config_window, text="Método:").grid(
        row=8, column=0, padx=5, pady=5, sticky=tk.W)
    OptionMenu(config_window, method_var, *options).grid(row=8, column=1, padx=5, pady=5, sticky="w")
    'Llamar a la función inicialmente y vincularla al cambio del menú desplegable'
    update_additional_config()
    method_var.trace("w", lambda *args: update_additional_config())
    '''
    ***************************************************************************
                                OPERACIONES MORFOLOGICAS
    ***************************************************************************
    '''
    morf_close_var = IntVar(value=configuracion['morf_close'])  
    morf_kernel = IntVar(value=configuracion['close_kernel'])
    # .........................................................................
    def toggle_morf(morf_close_var):
        if morf_close_var.get() == 1:
            mostrar_widget_morf("show")
        else:
            mostrar_widget_morf("hide")

    def mostrar_widget_morf(action):
        """Mostrar u ocultar los widgets relacionados con las operaciones morfologicas."""
        # Crear widgets solo si no existen
        if not hasattr(toggle_morf, "morf_widgets"):
            toggle_morf.morf_widgets = {
                "label": Label(config_window, text="Kernel:"),
                "entry": Entry(config_window, textvariable=morf_kernel, width=10),
                "scale": Scale(config_window, from_=1, to=55, resolution=1, orient=tk.HORIZONTAL, variable=morf_kernel)
            }
    
        if action == "show":
            # Mostrar widgets
            for widget_name, widget in toggle_morf.morf_widgets.items():
                widget.grid(row=15, column=["label", "entry", "scale"].index(widget_name), padx=5, pady=5, sticky=tk.W)
        elif action == "hide":
            # Ocultar widgets
            for widget in toggle_morf.morf_widgets.values():
                widget.grid_forget()
    # .........................................................................
    if morf_close_var.get() == 1:
        mostrar_widget_morf("show") # Mostrar configuracion actualizada previa
    'Operaciones morfologicas'
    Label(config_window, text="Op. morfologícas:").grid(
        row=14, column=0, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="No", variable=morf_close_var, value=0, command=lambda: toggle_morf(morf_close_var)).grid(
        row=14, column=1, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="Sí", variable=morf_close_var, value=1, command=lambda: toggle_morf(morf_close_var)).grid(
        row=14, column=2, padx=5, pady=5, sticky=tk.W)
    # .........................................................................
    
    '''
    ***************************************************************************
                                BUSQUEDA DE CONTORNOS
    ***************************************************************************
    '''
    Label(config_window, text="BUSQUEDA DE CONTORNOS:", font=("Arial", 12, "bold")).grid(
        row=17, column=0, columnspan=3, pady=10)
    # .........................................................................
    'Area minima'
    area_min_var = IntVar(value=configuracion['area_min'])
    Label(config_window, text="Area mínima:").grid(
        row=18, column=0, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="No", variable=area_min_var, value=0).grid(
        row=18, column=1, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="Sí", variable=area_min_var, value=1).grid(
        row=18, column=2, padx=5, pady=5, sticky=tk.W)
    # .........................................................................
    'Tamaño area'
    area_min_valor = tk.IntVar(value=configuracion['area_min_valor'])
    Label(config_window, text="Valor:").grid(
        row=19, column=0, padx=5, pady=5, sticky=tk.W)
    area_entry = Entry(config_window, textvariable=area_min_valor, width=10)
    area_entry.grid(
        row=19, column=1, padx=5, pady=5)
    Scale(config_window, from_=100, to=100000, resolution=10, orient=HORIZONTAL, variable=area_min_valor).grid(
        row=19, column=2, padx=5, pady=5, sticky=tk.W)
    # .........................................................................
    'Visualizar bordes'
    todos_bordes_var = IntVar(value=visualizacion['todos_bordes'])
    Label(config_window, text="Mostrar bordes:").grid(
        row=20, column=0, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="No", variable=todos_bordes_var, value=0).grid(
        row=20, column=1, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="Sí", variable=todos_bordes_var, value=1).grid(
        row=20, column=2, padx=5, pady=5, sticky=tk.W)
    # .........................................................................
    'Buscar contorno'
    borde_match_var = IntVar(value=visualizacion['borde_detectado'])
    Label(config_window, text="Solo resultado:").grid(
        row=21, column=0, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="No", variable=borde_match_var, value=0).grid(
        row=21, column=1, padx=5, pady=5, sticky=tk.W)
    Radiobutton(config_window, text="Sí", variable=borde_match_var, value=1).grid(
        row=21, column=2, padx=5, pady=5, sticky=tk.W)
    '''
    ***************************************************************************
                               GUARDAR & SALIR
    ***************************************************************************
    '''
    from tkinter import TclError
    
    def actualizar_parametros():
        """Actualizar la previsualización cuando cambien los parámetros (evitando valores vacios)."""
        #......................................................................
        configuracion['equaliz'] = equaliz_var.get()
        configuracion['bilateral'] = bilateral_var.get()
        try:
            configuracion['bilateral_tam'] = int(bilateral_tam.get())
        except TclError:
            pass  # Ignorar si el valor es inválido
        try:
            configuracion['bilateral_sigma'] = int(bilateral_sigma.get())
        except TclError:
            pass  # Ignorar si el valor es inválido
        #......................................................................
        configuracion['blurr'] = blurr_var.get()
        # configuracion['method'] = method_var.get()
        #......................................................................
        metodo_str = method_var.get()
        if metodo_str == "Manual":
            configuracion['method'] = 0
        elif metodo_str == "Media":
            configuracion['method'] = 1
        elif metodo_str == "Gaussiano":
            configuracion['method'] = 2
        elif metodo_str == "Canny":
            configuracion['method'] = 3
        #......................................................................
        try:
            configuracion['manual'] = int(manual_var.get())
        except TclError:
            pass  # Ignorar si el valor es inválido
        try:
            configuracion['neighborhood'] = int(neighborhood_var.get())
        except TclError:
            pass  # Ignorar si el valor es inválido
        configuracion['constant'] = constant_var.get()
        configuracion['canny_inf'] = canny_inf_var.get()
        configuracion['canny_sup'] = canny_sup_var.get()
        configuracion['canny_apert'] = canny_apert_var.get()
        configuracion['valor_apert'] = canny_apert_valor_var.get()
        configuracion['gradiente_L2'] = canny_gradL2_var.get()
        #......................................................................
        configuracion['morf_close'] = morf_close_var.get()
        try:
            configuracion['close_kernel'] = int(morf_kernel.get())
        except TclError:
            pass  # Ignorar si el valor es inválido
        #......................................................................  
        configuracion['area_min'] = area_min_var.get()
        try:
            configuracion['area_min_valor'] = int(area_min_valor.get())
        except TclError:
            pass  # Ignorar si el valor es inválido
        visualizacion['todos_bordes'] = todos_bordes_var.get()
        visualizacion['borde_detectado'] = borde_match_var.get()
        #......................................................................
        'Actualizar la previsualización'
        actualizar_previsualizacion(configuracion,visualizacion, label_previsualizacion, int((width*scale)/1.5), int((height*scale)/1.5))
    #..........................................................................
    'Vincular trazas de variables para actualizaciones en tiempo real'
    equaliz_var.trace("w", lambda *args: actualizar_parametros())
    bilateral_var.trace("w", lambda *args: actualizar_parametros())
    bilateral_tam.trace("w", lambda *args: actualizar_parametros())
    bilateral_sigma.trace("w", lambda *args: actualizar_parametros())
    blurr_var.trace("w", lambda *args: actualizar_parametros())
    method_var.trace("w", lambda *args: actualizar_parametros())
    manual_var.trace("w", lambda *args: actualizar_parametros())
    neighborhood_var.trace("w", lambda *args: actualizar_parametros())
    constant_var.trace("w", lambda *args: actualizar_parametros())
    canny_inf_var.trace("w", lambda *args: actualizar_parametros())
    canny_sup_var.trace("w", lambda *args: actualizar_parametros())
    canny_apert_var.trace("w", lambda *args: actualizar_parametros())
    canny_apert_valor_var.trace("w", lambda *args: actualizar_parametros())
    canny_gradL2_var.trace("w", lambda *args: actualizar_parametros()) 
    morf_close_var.trace("w", lambda *args: actualizar_parametros()) 
    morf_kernel.trace("w", lambda *args: actualizar_parametros()) 
    area_min_var.trace("w", lambda *args: actualizar_parametros())
    area_min_valor.trace("w", lambda *args: actualizar_parametros())
    todos_bordes_var.trace("w", lambda *args: actualizar_parametros())
    borde_match_var.trace("w", lambda *args: actualizar_parametros())
    # .........................................................................
    'Guardar'
    btn_guardar = Button(config_window, text="Guardar configuración",
              command=lambda: guardar_configuracion(
                  equaliz_var,
                  bilateral_var,
                  bilateral_tam,
                  bilateral_sigma,
                  blurr_var,
                  method_var,
                  manual_var,
                  neighborhood_var,
                  constant_var,
                  canny_inf_var,
                  canny_sup_var,
                  canny_apert_var,
                  canny_apert_valor_var,
                  canny_gradL2_var,
                  morf_close_var,
                  morf_kernel,
                  area_min_var,
                  area_min_valor
                  ))
    btn_guardar.grid(
        row=0, column=3, columnspan=3, pady=20)
    # .........................................................................
    'Salir'
    btn_cerrar = Button(config_window, text="Cerrar ventana", command=config_window.destroy)
    btn_cerrar.grid(
        row=0, column=6, columnspan=3, pady=20)


    
def model_yolo():
    
    global results
    
    from ultralytics import YOLO
    'cargar modelo segmentacion'
    model = YOLO("yolo11n-seg_boss.pt") # segmentacion BOSS
    results = model(filepath)
    results[0].show()
    
    'Comprobar si hay máscaras detectadas'
    if results[0].masks and len(results[0].masks.data) > 0:
        boton_recorte.config(state=tk.NORMAL)
    
def filtrar_rebabas():
    
    'Imagen de contorno relleno de blanco CON REBABAS - FONDO NEGRO'
    black= np.full((height,width, 3),0, dtype=np.uint8)
    todos_contornos=-1   # (solo hay un unico contorno en esa variable, contorno exterior con rebabas)
    blanco=[255,255,255]  # relleno color blanco
    thresh2=cv2.drawContours(black, [closest_contour],todos_contornos,blanco,thickness=-1) #{thickness=-1}: Relleno del interior del contorno
    thresh2 = cv2.cvtColor(thresh2, cv2.COLOR_BGR2GRAY)
    
   
    kernelsize=(3,3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernelsize) #{cv2.MORPH_RECT: elemento estructural rectangular}
    thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_OPEN, kernel) #{cv2.MORPH_OPEN: apertura}
    
    'Mostrar la imagen con el contorno dibujado'
    imagen=ResizeWithAspectRatio(thresh2,height=500)
    cv2.imshow("Rebabas filtradas", imagen)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    pass

def recortar_boss():  
    
    global results
    global area_recorte, contorno_recorte
    
    original_image = cv2.imread(filepath)
    mask = results[0].masks.data[0]  # Tomar la primera (y única) máscara
    
    'Convertir la máscara a binaria y ajustar dimensiones'
    mask_binary = mask.cpu().numpy().astype(np.uint8) * 255
    mask_resized = cv2.resize(mask_binary, (original_image.shape[1], original_image.shape[0]), interpolation=cv2.INTER_NEAREST)

    'Aplicar la máscara a la imagen original'
    masked_image = cv2.bitwise_and(original_image, original_image, mask=mask_resized)
    
    'Calcular los contornos en la máscara binaria'
    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    contorno_recorte = max(contours, key=cv2.contourArea)
    area_recorte = cv2.contourArea(contorno_recorte)
    print(f"area contorno recortado: {area_recorte}")

    'Mostrar la imagen recortada'
    imagen=ResizeWithAspectRatio(masked_image,height=500)
    cv2.imshow("Imagen Recortada", imagen)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    'Mostrar contorno en la imagen'
    ancho_contorno = max(2, int(max(height, width)/500))  # Asegura que el grosor mínimo sea 2
    imagen = masked_image.copy()
    cv2.drawContours(imagen, [contorno_recorte], -1, (0, 255, 0), thickness=ancho_contorno)

    'Redimensionar la imagen final para mostrarla en pantalla'
    imagen_contorno_recorte = ResizeWithAspectRatio(imagen, height=500)
    
    'Mostrar la imagen recortada con el contorno'
    cv2.imshow("Contorno recorte", imagen_contorno_recorte)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    

       
'''
*******************************************************************************
                    PROGRAMA PRINCIPAL
*******************************************************************************
'''       
'Crear la ventana principal'
root = tk.Tk()
root.title("Ajuste binarizacion adaptativa cv2")
root.state('zoomed')  # Maximiza la ventana en Windows
'Obtener el tamaño de la pantalla'
ancho_pantalla = root.winfo_screenwidth()
alto_pantalla = root.winfo_screenheight()
'Dimensiones de la imagen a mostrar'
CANVAS_WIDTH = int(ancho_pantalla/1.2)
CANVAS_HEIGHT = int(ancho_pantalla/3.0)
# .............................................................................
'Variables globales'
img = None
gray_img = None
threshold_img = None
canvas = None
image_on_canvas = None
photo = None
# export_img = None
template_path = ""  # Ruta de la plantilla seleccionada
mostrar_plantilla = False
filepath = None
# .............................................................................
'Frame para el canvas'
canvas_frame = tk.Frame(root)
canvas_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)
# .............................................................................
'MENU PRINCIPAL'
control_frame = tk.Frame(root)
control_frame.pack(side=tk.BOTTOM, padx=10, pady=10)

'''
*******************************************************************************
                                    PLANTILLA
*******************************************************************************
'''
'Cargar plantilla'
btn_cargar_plantilla = Button(control_frame, text="Cargar plantilla", command=cargar_plantilla)
btn_cargar_plantilla.grid(row=0, column=0, padx=5, pady=5)
'Mostrar el nombre del archivo'
plantilla_label = Label(control_frame, text="Plantilla: Ninguna seleccionada", anchor="w")
plantilla_label.grid(row=0, column=1, padx=5, pady=5)
'Mostrar contorno de la plantilla'
boton_mostrar_plantilla = Button(control_frame, text="Mostrar plantilla", command=mostrar_plantilla_func, state=tk.DISABLED)
boton_mostrar_plantilla.grid(row=0, column=2, padx=5, pady=5)
'''
*******************************************************************************
                                    IMAGEN
*******************************************************************************
'''
'cargar imagen'
boton_cargar = Button(control_frame, text="Cargar imagen", command=load_image, state=tk.DISABLED)
boton_cargar.grid(row=1, column=0, padx=5, pady=5)
'Mostrar el nombre del archivo'
imagen_label = Label(control_frame, text="Imagen: Ninguna seleccionada", anchor="w")
imagen_label.grid(row=1, column=1, padx=5, pady=5)
'Mostrar imagen original'
boton_mostrar_original = Button(control_frame, text="Mostrar original", command=mostrar_original, state=tk.DISABLED)
boton_mostrar_original.grid(row=1, column=2, padx=5, pady=5)
'''
*******************************************************************************
                    BOTONES: configuracion & exportar
*******************************************************************************
'''
'Botón para abrir configuración'
btn_configuracion = Button(control_frame, text="Configuración", command=abrir_configuracion, state=tk.DISABLED)
btn_configuracion.grid(row=2, column=0, padx=5, pady=5)
'Exportar resultado'
boton_exportar = Button(control_frame, text="Exportar", command=export_image, state=tk.DISABLED)
boton_exportar.grid(row=2, column=2, padx=5, pady=5)

'''
*******************************************************************************
                            DIBUJAR BORDES
*******************************************************************************
'''
'actualizar imagen'
boton_actualizar = Button(control_frame, text="Aplicar configuración", command=update_image, state=tk.DISABLED)
boton_actualizar.grid(row=3, column=0, padx=5, pady=5)
'dibujar contornos'
boton_dibujar = Button(control_frame, text="Dibujar contornos", command=apply_contours, state=tk.DISABLED)
boton_dibujar.grid(row=3, column=1, padx=5, pady=5)
'buscar el contorno más parecido'
boton_buscar = Button(control_frame, text="Buscar contorno", command=apply_find_closest_contour, state=tk.DISABLED)
boton_buscar.grid(row=3, column=2, padx=5, pady=5)
'Mostrar el nombre del archivo'
contorno_label = Label(control_frame, text=" ", anchor="w")
contorno_label.grid(row=3, column=3, padx=5, pady=5)
'''
*******************************************************************************
                            MEDIR REBABAS
*******************************************************************************
'''
'best-fit'
boton_model = Button(control_frame, text="Buscar boss", command=model_yolo, state=tk.DISABLED)
boton_model.grid(row=4, column=0, padx=5, pady=5)
'filtrado rebabas'
boton_filtrar = Button(control_frame, text="Filtrar rebabas", command=abrir_vent_rebabas, state=tk.DISABLED)
boton_filtrar.grid(row=4, column=1, padx=5, pady=5)
'mostrar señal de alturas rebabas'
boton_recorte = Button(control_frame, text="Mostrar recorte rebabas", command=recortar_boss, state=tk.DISABLED)
boton_recorte.grid(row=4, column=2, padx=5, pady=5)
# .............................................................................
'Iniciar la aplicación'
root.mainloop()

 # from scipy.optimize import minimize

# def compute_centroid(contour):
#     """ Calcula el centroide de un contorno. """
#     M = cv2.moments(contour)
#     if M["m00"] == 0:  # Evitar división por cero
#         return np.array([0, 0], dtype=np.float32)
#     cx = M["m10"] / M["m00"]
#     cy = M["m01"] / M["m00"]
#     return np.array([cx, cy], dtype=np.float32)

# def normalize_contour(contour):
#     """ Desplaza un contorno al origen restando su centroide. """
#     centroid = compute_centroid(contour)
#     return contour - centroid, centroid

# def compute_distance(contour1, contour2):
#     """ Calcula la distancia promedio entre dos contornos de igual número de puntos. """
#     return np.mean(np.linalg.norm(contour1 - contour2, axis=1))



def center_contour(contour):
    centroid = np.mean(contour, axis=0)
    return contour - centroid, centroid


def resample_contour(contour, num_points):
    """ Interpola un contorno a un número específico de puntos. """
    contour = np.vstack(contour)  # Asegurar que sea una matriz Nx2
    total_length = np.cumsum(np.linalg.norm(np.diff(contour, axis=0), axis=1))
    total_length = np.insert(total_length, 0, 0)  # Insertar el primer punto

    # Crear una lista de puntos interpolados
    interpolated_points = []
    distances = np.linspace(0, total_length[-1], num_points)

    for d in distances:
        index = np.searchsorted(total_length, d) - 1
        t = (d - total_length[index]) / (total_length[index + 1] - total_length[index])
        new_point = (1 - t) * contour[index] + t * contour[index + 1]
        interpolated_points.append(new_point)

    return np.array(interpolated_points, dtype=np.float32)

def initial_scale(contour1, contour2):
    'Calcular la escala inicial basada en el tamaño relativo de los contornos'
    size1 = np.max(np.linalg.norm(contour1 - np.mean(contour1, axis=0), axis=1))
    size2 = np.max(np.linalg.norm(contour2 - np.mean(contour2, axis=0), axis=1))
    return size1 / size2

def transform_contour(contour, scale, angle, tx, ty):
    """ Aplica escala, rotación y traslación a un contorno. """
    # Matriz de rotación
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle), np.cos(angle)]])
    # Escalado, rotación y traslación
    transformed = scale * (contour @ R.T) + np.array([tx, ty])
    return transformed

def objective_function(params, contour1, contour2):
    """ Calcula la diferencia entre contornos. """
    scale, angle, tx, ty = params
    transformed_contour2 = transform_contour(contour2, scale, angle, tx, ty)
    'Calcular error como la distancia promedio entre los contornos'
    error = np.mean(np.linalg.norm(contour1 - transformed_contour2, axis=1))
    return error


# def compute_distance(contour1, contour2):
#     """ Calcula la distancia promedio entre dos contornos de igual número de puntos. """
#     return np.mean(np.linalg.norm(contour1 - contour2, axis=1))

# def transform_contour2(contour, scale, angle, tx, ty):
#     """ Aplica escala, rotación y traslación a un contorno. """
#     # Matriz de rotación
#     R = np.array([[np.cos(angle), -np.sin(angle)],
#                   [np.sin(angle), np.cos(angle)]])
#     # Escalado, rotación y traslación
#     scale = 1.0
#     transformed = scale * (contour @ R.T) + np.array([tx, ty])
#     return transformed

# def objective_function2(params, contour1, contour2):
#     """ Minimiza la distancia entre contornos transformando contour2. """
#     scale, angle, tx, ty = params
#     transformed_contour2 = transform_contour2(contour2, scale, angle, tx, ty)
#     return compute_distance(contour1, transformed_contour2)


contour1 = template_contour
contour2 = closest_contour


# Estimación de la escala entre dos nubes de puntos
scale_factor = initial_scale(contour1, contour2)
# Aplicar la escala a contour2
contour2 = contour2 * scale_factor

# Remuestrear ambos contornos al mismo número de puntos
num_points = 1000
contour1_resampled = resample_contour(contour1, num_points)
contour2_resampled = resample_contour(contour2, num_points)

# Centrar contornos en el origen
contour1_centered, centroid1 = center_contour(contour1_resampled)
contour2_centered, centroid2 = center_contour(contour2_resampled)

contour1_pos = contour1_centered+centroid1
contour2_pos = contour2_centered+centroid1

dim_x = max(contour2_pos[:,0])-min(contour2_pos[:,0])
dim_y = max(contour2_pos[:,1])-min(contour2_pos[:,1])
image = np.ones((int(dim_x*3.0), int(dim_y*3.0), 3), dtype=np.uint8) * 255
contour1_int = (contour1_pos).astype(np.int32)
contour2_int = (contour2_pos).astype(np.int32)
cv2.drawContours(image, [contour1_int], -1, (0, 255, 0), 2)  # Contorno 1 en verde
cv2.drawContours(image, [contour2_int], -1, (0, 0, 255), 2)  # Contorno 2 ajustado en rojo
# cv2.drawContours(image, [centroid1], -1, (0, 0, 255), 2)     # Centroide1  en rojo
centroid1_int = tuple(np.round(centroid1).astype(int))  # Convertir el centroide a coordenadas enteras
cv2.circle(image, centroid1_int, radius=5, color=(255, 0, 0), thickness=-1)  # Azul y relleno
cv2.imshow("Contornos centrados", image)
cv2.waitKey(0)
cv2.destroyAllWindows()




'''
*******************************************************************************
                            BEST-FIT
*******************************************************************************
'''

import open3d as o3d

# Contorno objetivo (verde) y contorno original (rojo)
contour_target = contour1_pos  # Contorno objetivo (verde)
contour_original = contour2_pos  # Contorno original (rojo)

# Convertir a (N, 3) añadiendo una columna de ceros
contour_target_3d = np.hstack((contour_target, np.zeros((contour_target.shape[0], 1))))
contour_original_3d = np.hstack((contour_original, np.zeros((contour_original.shape[0], 1))))

# Normalizar y preparar para 3D
def prepare_3d_points(contour):
    contour = contour.astype(np.float64)  # Asegurarse de float64
    return np.hstack((contour, np.zeros((contour.shape[0], 1))))  # Añadir z = 0

contour_target_3d = prepare_3d_points(contour_target)
contour_original_3d = prepare_3d_points(contour_original)

# Convertir a formato Open3D
target_pc = o3d.geometry.PointCloud()
source_pc = o3d.geometry.PointCloud()
target_pc.points = o3d.utility.Vector3dVector(contour_target_3d)
source_pc.points = o3d.utility.Vector3dVector(contour_original_3d)


# Estimación de normales para ambas nubes de puntos
source_pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
target_pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))


# Configurar el umbral de distancia (threshold) y la transformación inicial
threshold = 0.5  # Distancia máxima para que los puntos se consideren coincidentes
trans_init = np.eye(4)  # Transformación inicial (identidad)

#..............................................................................
'Estimador de transformación PointToPlane'
# estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPlane()
'Estimador de transformación PointToPoint'
estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
'Estimador de transformación GeneralizedICP'
# estimation_method = o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(epsilon=1e-6, kernel=None)
#..............................................................................
# Ejecutar el ICP con el estimador elegido
reg_p2p = o3d.pipelines.registration.registration_icp(
    source_pc, target_pc, threshold, trans_init, estimation_method
)


# Mostrar los resultados
print("Matriz de transformación:", reg_p2p.transformation)

#..............................................................................
'Transformar el contorno original'
source_pc.transform(reg_p2p.transformation)
contour2_aligned_3d = np.asarray(source_pc.points)

# Extraer solo X e Y para visualización en 2D
contour2_aligned = contour2_aligned_3d[:, :2]

# Dibujar contornos
dim_x = max(contour_target[:, 0]) - min(contour_target[:, 0])
dim_y = max(contour_target[:, 1]) - min(contour_target[:, 1])
image = np.ones((int(dim_x * 3.0), int(dim_y * 3.0), 3), dtype=np.uint8) * 255
cv2.drawContours(image, [contour_target.astype(np.int32)], -1, (0, 255, 0), 2)  # Objetivo en verde
cv2.drawContours(image, [contour_original.astype(np.int32)], -1, (0, 0, 255), 2)  # Original en rojo
cv2.drawContours(image, [contour2_aligned.astype(np.int32)], -1, (255, 0, 0), 2)  # Alineado en azul
cv2.imshow("Alineación ICP", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# # Crear nubes de puntos
# target_pc = o3d.geometry.PointCloud()
# source_pc = o3d.geometry.PointCloud()
# target_pc.points = o3d.utility.Vector3dVector(contour_target_3d)
# source_pc.points = o3d.utility.Vector3dVector(contour_original_3d)

# # Parámetros de ICP
# threshold = 1.0
# trans_init = np.eye(4)

# # ICP con estimación de escala
# reg_p2p_scaled = o3d.pipelines.registration.registration_icp(
#     source_pc, target_pc, threshold, trans_init,
#     o3d.pipelines.registration.TransformationEstimationForScaledICP()
# )

# # Obtener resultados
# print("Transformación encontrada (con escala):")
# print(reg_p2p_scaled.transformation)

# # Aplicar la transformación con escala
# source_pc.transform(reg_p2p_scaled.transformation)
# contour2_aligned = np.asarray(source_pc.points)

# # Dibujar contornos
# dim_x = max(contour_target[:, 0]) - min(contour_target[:, 0])
# dim_y = max(contour_target[:, 1]) - min(contour_target[:, 1])
# image = np.ones((int(dim_x * 3.0), int(dim_y * 3.0), 3), dtype=np.uint8) * 255
# cv2.drawContours(image, [contour_target.astype(np.int32)], -1, (0, 255, 0), 2)  # Objetivo en verde
# cv2.drawContours(image, [contour_original.astype(np.int32)], -1, (0, 0, 255), 2)  # Original en rojo
# cv2.drawContours(image, [contour2_aligned.astype(np.int32)], -1, (255, 0, 0), 2)  # Alineado en azul
# cv2.imshow("Alineación ICP", image)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

