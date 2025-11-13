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
*/
//1. define cuantas galaxias y estrellas tendra la simulacion


#include <stdio.h>

#define NUM_GALAXIES 4
#define STARS_PER_GALAXY 256


__device__ int pseudoRandom(int seed) {
    return (seed * 37 + 17) % 10;
}

// cada estrella debe de calcular su propio brillo, un numero entre 0 y 9 y mostrarlo
__global__ void stars() {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    int globalId = tid + bid * blockDim.x;

    int randomNumber = pseudoRandom(globalId);

    printf("Galaxia: %d - Estrella: %d -> Brillo: %d\n",
           bid, tid, randomNumber);
}


int main() {
    stars<<<4, 256>>>();
    cudaDeviceSynchronize();
    return 0;
}
