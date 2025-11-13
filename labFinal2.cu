/* Laboratorio: pintando el universo paralelo
 Integrantes:
    - Gerardo Pineda 22880
    - Francis Aguilar 22243
    - Angela Garcia


Objetivo general: 
simular una galaxia digital usando CUDA, comprendiendo cómo los bloques, 
hilos, sincronizacion y memoria compartida permiten realizar tareas en paralelo dentro de la GPU

*/ 


// Fase 1: construcción de la galaxia
/*
Crear la estructura base del programa que simule varias galaxias (bloques)
con multiples estrellas (hilos) en cada galaxia. Cada estrella debe de tener brillo diferente

Fase 2: sincronizando estrellas
objetivo: aseguar que todas las estrellas dentro de una misma galaxia coordinen
antes de imprimir su brillo, aplicando sincronizacion de hilos dentro del bloque


*/



#include <stdio.h>

__device__ int pseudoRandom(int seed) {
    return (seed * 37 + 17) % 10;
}

__global__ void stars(int bid) {
    int tid = threadIdx.x;
    // int bid = blockIdx.x;

    int globalId = tid + bid * blockDim.x;

    __shared__ int brillos[256];

    int brillo = pseudoRandom(globalId);
    brillos[tid] = brillo;

    __syncthreads();

    // printf(">>>> Galaxia: %d completada\n", bid);

    if (tid == 0) {
        printf(">>>> Galaxia: %d completada\n", bid);
        for (int i = 0; i < blockDim.x; i++) {
            printf("Estrella %d -> Brillo %d\n", i, brillos[i]);
        }
        printf("\n");
    }
}

int main() {
    int galaxias = 3;    
    int estrellas = 256;   

    for (int g = 0; g < galaxias; g++) {
        stars<<<1, estrellas>>>(g);  
        cudaDeviceSynchronize();     
    }
    return 0;
}
