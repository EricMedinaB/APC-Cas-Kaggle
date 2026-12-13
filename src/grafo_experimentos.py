"""
Created on 12/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from collections import deque

from models.mod_artefactos import ReferenciaArtefacto


# ======
# GRAFO
# ======

class Grafo:
    def __init__(self) -> None:
        self.nodos: list[Nodo] = []
        self.nodos_por_id: dict[int, Nodo] = {}

    def addNodo(self, id: int) -> None:
        if id < 0:
            raise ValueError("El ID no puede ser negativo.")

        if self.getNodo(id)[1]:
            raise ValueError(f"El nodo {id} ya existe.")

        nodo = Nodo(id)

        self.nodos.append(nodo)
        self.nodos_por_id[id] = nodo

    def getNodo(self, id: int) -> tuple[Nodo | None, bool]:
        nodo = self.nodos_por_id.get(id)
        return nodo, nodo is not None

    def addArista(
        self,
        artefactos: list[ReferenciaArtefacto],
        id_origen: int,
        id_destino: int
    ) -> bool:
        nodo_origen, _ = self.getNodo(id_origen)
        nodo_destino, _ = self.getNodo(id_destino)

        if nodo_origen is None or nodo_destino is None:
            return False

        arista = Arista(nodo_origen, nodo_destino, artefactos)

        nodo_origen.addHijo(arista)
        nodo_destino.addPadre(arista)

        return True

    def tieneCiclos(self) -> tuple[list[Nodo], bool]:
        """Detecta ciclos con Tarjan y devuelve sus nodos en orden de inserción."""
        indice = 0

        indices: dict[Nodo, int] = {}
        lowlink: dict[Nodo, int] = {}

        pila: list[Nodo] = []
        en_pila: set[Nodo] = set()

        nodos_en_ciclos: set[Nodo] = set()

        def dfs(nodo: Nodo) -> None:
            nonlocal indice

            indices[nodo] = indice
            lowlink[nodo] = indice
            indice += 1

            pila.append(nodo)
            en_pila.add(nodo)

            for arista in nodo.aristas_hijos:
                vecino = arista.destino

                if vecino not in indices:
                    dfs(vecino)

                    lowlink[nodo] = min(
                        lowlink[nodo],
                        lowlink[vecino]
                    )

                elif vecino in en_pila:
                    lowlink[nodo] = min(
                        lowlink[nodo],
                        indices[vecino]
                    )

            # La raíz de una componente fuertemente conexa cierra el grupo en la pila.
            if lowlink[nodo] == indices[nodo]:
                componente: list[Nodo] = []

                while True:
                    actual = pila.pop()
                    en_pila.remove(actual)
                    componente.append(actual)

                    if actual is nodo:
                        break

                # Una componente contiene un ciclo si:
                # - Tiene más de un nodo.
                # - O tiene un único nodo con un bucle propio.
                es_ciclo = (
                    len(componente) > 1
                    or any(
                        arista_hija.destino is nodo
                        for arista_hija in nodo.aristas_hijos
                    )
                )

                if es_ciclo:
                    nodos_en_ciclos.update(componente)

        for nodo in self.nodos:
            if nodo not in indices:
                dfs(nodo)

        # Recorrer la lista original mantiene estable el orden de los nodos cíclicos.
        nodos_ciclicos = [
            nodo for nodo in self.nodos
            if nodo in nodos_en_ciclos
        ]

        return nodos_ciclicos, bool(nodos_ciclicos)


    def ordenTopologico(self) -> list[int]:
        """Ordena los nodos con Kahn y lanza ValueError si hay ciclos."""
    
        grados = {
            nodo: len(nodo.aristas_padres)
            for nodo in self.nodos
        }
    
        cola = deque(
            nodo for nodo in self.nodos
            if grados[nodo] == 0
        )
    
        orden = []
    
        while cola:
            nodo = cola.popleft()
            orden.append(nodo.experiment_id)
    
            for arista in nodo.aristas_hijos:
                hijo = arista.destino
                grados[hijo] -= 1
    
                if grados[hijo] == 0:
                    cola.append(hijo)
    
        if len(orden) != len(self.nodos):
            raise ValueError("El grafo contiene ciclos")
    
        return orden

    def getDescendientes(self, id: int) -> list[int]:
        nodo, existe = self.getNodo(id)
    
        if not existe or nodo is None:
            raise ValueError(f"El nodo {id} no existe.")
    
        visitados: set[Nodo] = {nodo}
        descendientes: list[int] = []
    
        def dfs(actual: Nodo) -> None:
            for arista in actual.aristas_hijos:
                hijo = arista.destino
    
                if hijo not in visitados:
                    visitados.add(hijo)
                    descendientes.append(hijo.experiment_id)
                    dfs(hijo)
    
        dfs(nodo)
    
        return descendientes
    
    
# ======
# NODO
# ======

class Nodo:
    def __init__(self, id: int) -> None:
        self.experiment_id = id
        self.aristas_hijos: list[Arista] = []
        self.aristas_padres: list[Arista] = []

    def addPadre(self, arista: Arista) -> None:
        self.aristas_padres.append(arista)

    def addHijo(self, arista: Arista) -> None:
        self.aristas_hijos.append(arista)

    def getAristaHijo(
        self,
        id_destino: int
    ) -> tuple[Arista | None, bool]:
        arista = next(
            (
                arista_hija for arista_hija in self.aristas_hijos
                if arista_hija.destino.experiment_id == id_destino
            ),
            None
        )
        return arista, arista is not None

    def getAristaPadre(
        self,
        id_origen: int
    ) -> tuple[Arista | None, bool]:
        arista = next(
            (
                arista_padre for arista_padre in self.aristas_padres
                if arista_padre.origen.experiment_id == id_origen
            ),
            None
        )
        return arista, arista is not None


# =======
# ARISTA
# =======

class Arista:
    def __init__(
        self,
        origen: Nodo,
        destino: Nodo,
        artefactos: list[ReferenciaArtefacto]
    ) -> None:
        self.origen = origen
        self.destino = destino
        self.artefactos = artefactos

    def getOrigen(self) -> Nodo:
        return self.origen

    def getDestino(self) -> Nodo:
        return self.destino

    def getArtefactos(self) -> list[ReferenciaArtefacto]:
        return self.artefactos

    def getReferenciaArtefacto(
        self,
        clave: str
    ) -> tuple[ReferenciaArtefacto | None, bool]:
        artefacto = next(
            (referencia for referencia in self.artefactos if referencia.clave == clave),
            None
        )
        return artefacto, artefacto is not None
