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

Fase 3: Galaxias inteligentes (memoria compartida)
Objetivo: implementar memoria compartida para que las estrellas dentro de una galaxia 
puedan colaborar calculando un brillo promedio

*/


#include <stdio.h>

__device__ int pseudoRandom(int seed) {
    return (seed * 37 + 17) % 10;
}

__global__ void stars(int bid,  float* promedios) {
    int tid = threadIdx.x;

    int globalId = tid + bid * blockDim.x;
    //promedios 

    __shared__ int brillos[256];

    int brillo = pseudoRandom(globalId);
    brillos[tid] = brillo;

    __syncthreads();

    if (tid == 0) {
        int suma = 0;
        for (int i = 0; i < blockDim.x; i++) {
            suma += brillos[i];
        }
        
        float promedio = (float)suma / blockDim.x;
        promedios[bid] = promedio;

        printf(">>> Galaxia %d: Promedio de brillo = %.2f\n", bid, promedio);
    }


    
}





int main() {
    int galaxias = 3;    
    int estrellas = 5;   

    float* d_promedios;

    cudaMalloc(&d_promedios, galaxias * sizeof(float));

    for (int g = 0; g < galaxias; g++) {
        stars<<<1, estrellas>>>(g, d_promedios);  
         
    }

    cudaDeviceSynchronize();    


    float h_promedios[3];
    cudaMemcpy(h_promedios, d_promedios, galaxias * sizeof(float), cudaMemcpyDeviceToHost);

    // Encontrar el promedio más alto
    int mejor = 0;
    for (int i = 1; i < galaxias; i++) {
        if (h_promedios[i] > h_promedios[mejor]) {
            mejor = i;
        }
    }

    printf("\n>>> La galaxia con mayor promedio de brillo es: Galaxia %d (%.2f)\n",
           mejor, h_promedios[mejor]);

    cudaFree(d_promedios);
    return 0;
}
