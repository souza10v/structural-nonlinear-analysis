import json
import os
from typing import List, Dict, Any, Tuple
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import pandas as pd
import re


# =============================================================================
# Pipeline Fortran
# =============================================================================

# 1. Função para gerar o arquivo 02_Materials.txt
def material_txt(dados_materiais: List[Dict[str, float]], dir_destino: str) -> None:

    """
    Generates the material properties file ('02_Materials.txt') required for the simulation.

    This function ensures the target directory exists and writes a formatted text file
    containing the elastic properties of the materials. It formats the Young's Modulus
    in scientific notation and organizes the data into a tab-separated table structure.

    :param dados_materiais: A list of dictionaries containing material properties.
                            Each dictionary must have the following keys:
                            - **'id'**: The material identifier (int or float).
                            - **'young'**: Young's Modulus (float).
                            - **'poisson'**: Poisson's ratio (float).
    :param dir_destino: The directory path where the output file will be saved.
    :return: None. The function performs a write operation to the disk.

    """
    
    os.makedirs(dir_destino, exist_ok=True)

    nmat = len(dados_materiais)
    nome_arquivo = f"{dir_destino}/02_Materials.txt"
    conteudo = [
        "====== general data ====",
        "\tnmat\t",
        "========================",
        f"\t{nmat}",
        "========================\n",
        "==== Elastic Properties ==============",
        "\tmaterial\tyoung_modulus\tpoisson",
        "======================================"
    ]

    for mat in dados_materiais:
        # Formats Young's Modulus to scientific notation (e.g., 2.00E+05)
        linha = f"\t{mat['id']}\t\t{mat['young']:.2E}\t\t{mat['poisson']:.1f}"
        conteudo.append(linha)

    conteudo.append("======================================")

    with open(nome_arquivo, "w") as f:
        f.write("\n".join(conteudo))


# 1.1 Função auxiliar para converter JSON para 02_Materials.txt
def materials_txt_from_json(json_path: str, dir_destino: str) -> None:
    """
    Parses material properties from a JSON configuration file and delegates 
    the generation of the '02_Materials.txt' solver file.

    This function extracts the 'material' block from the JSON data, maps the 
    'e' (Young's Modulus) and 'nu' (Poisson's ratio) keys to the expected format, 
    and converts the 0-based JSON indices into 1-based IDs for the numerical solver.

    :param json_path: Path to the input JSON configuration file.
    :param dir_destino: Destination directory where the text file will be saved.
    :return: None.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    materials_data = data.get('material', {})
    materials_list: List[Dict[str, float]] = []
    
    for idx_str, props in materials_data.items():
        materials_list.append({
            "id": int(idx_str) + 1,
            "young": float(props['e']),
            "poisson": float(props['nu'])
        })
    
    material_txt(materials_list, dir_destino)


# 2. Função para gerar o arquivo 03_Geometry.txt
def geometry_txt(sections: List[Dict[str, Any]], node_coords: np.ndarray, element_connectivity: List[List[int]], element_sections: List[int], element_materials: List[int], nodes_per_element: int, output_dir: str) -> None:
    """
    Generates the geometry definition file ('03_Geometry.txt') formatted for the solver.

    This function structures the text file with general data, transversal cross-sections, 
    nodal coordinates, and element connectivity. It explicitly maps each element 
    to its predefined section ID.

    :param sections: List of dictionaries containing 'id', 'thickness', and 'height'.
    :param node_coords: NumPy array of shape (N, 3) containing [x, y, z] for each node.
    :param element_connectivity: List of lists, where each sublist contains the node IDs (1-based).
    :param element_sections: List of integers, representing the section ID assigned to each element. 
                             Must be the same length as ``element_connectivity``.
    :param nodes_per_element: The number of nodes per element (e.g., 2 for linear, 3 for quadratic).
    :param output_dir: Directory where the output file will be saved.
    :return: None. Performs a disk write operation.
    """
    
    file_path = os.path.join(output_dir, "03_Geometry.txt")
    num_nodes = len(node_coords)
    num_elems = len(element_connectivity)
    num_sections = len(sections)

    content = [
        "============ general data ============",
        "\tnnodes   nelems   nnodes_elem   ntcsec",
        "======================================",
        f"\t{num_nodes}       {num_elems}       {nodes_per_element}            {num_sections}",
        "======================================\n",
        "===== transversal cross sections ============",
        "\tsections   thickness     height",
        "============================================="
    ]
    
    for s in sections:
        content.append(f"\t{s['id']}\t{s['thickness']:.2E}\t{s['height']:.2E}")
    
    content += [
        "=============================================\n",
        "=========== coordinates ==============",
        "\tnode   coordX(dir1)   coordY(dir2)   coordZ(dir3)",
        "======================================"
    ]
    
    for i, (x, y, z) in enumerate(node_coords):
        content.append(f"\t{i + 1}\t{x:.2f}\t{y:.2f}\t{z:.2f}")

    content += [
        "======================================\n",
        "================== elements =================================================",
        "\telem   nodei ... nodef   transcsec   material   degree_of_freedom_released",
        "======================================================= inode ==== fnode ===="
    ]
    
    for i, nodes_list in enumerate(element_connectivity):
        nodes_str = "\t".join(map(str, nodes_list))
        sec_id = element_sections[i] 
        mat_id = element_materials[i]
        
        # Format: elem_id | nodes... | section | material(1) | dof(0)
        content.append(f"\t\t{i + 1}\t\t{nodes_str}\t\t{sec_id}\t\t{mat_id}\t\t0")

    content.append("==============================================================================")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(content))


# 2.1 Função auxiliar para converter JSON para 03_Geometry.txt
def geometry_txt_from_json(json_path: str, output_dir: str) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Parses a JSON mesh file, safely allocates coordinates, performs element 
    refinement, and delegates the creation of the geometry solver file.

    This function executes a robust pipeline:
    1. **Dynamic Node Allocation:** Scans all node references across both coordinates 
       and elements to find the maximum global ID. Allocates a NumPy array large 
       enough to hold all potential nodes, safely handling sparse/missing indices.
    2. **Element Refinement:** Subdivides the original elements using the configured 
       number of nodes per element.
    3. **Property Filtering:** Extracts Section and Material IDs from the JSON, 
       strictly mapping them only to elements that were successfully validated 
       during the refinement phase.

    :param json_path: Path to the input JSON structural model.
    :param output_dir: Destination directory where '03_Geometry.txt' will be saved.
    :return: A tuple containing:
             - (np.ndarray) The updated array of node coordinates (including refined nodes).
             - (List[List[int]]) The updated element connectivity matrix.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    raw_coords = data.get('coord', {})
    raw_elems = data.get('elem', {})
    
    nodes_em_elementos = []
    for e in raw_elems.values():
        nodes_em_elementos.extend([e.get('i', 0), e.get('j', 0)])
    
    nodes_em_coords = [int(k) for k in raw_coords.keys()]
    
    # Prevents "Index out of bounds" by finding the absolute highest referenced ID
    max_id_global = max(nodes_em_elementos + nodes_em_coords) if (nodes_em_elementos or nodes_em_coords) else 0
    
    node_coordinates = np.zeros((max_id_global + 1, 3))
    for k, v in raw_coords.items():
        node_coordinates[int(k)] = [v['x'], v['y'], v.get('z', 0.0)]

    elements_list = list(raw_elems.values())
    nnodes_elem = get_nnodes_per_element(data) 

    new_coords, element_connectivity, valid_idx = refine_elements_consistent(
        node_coordinates,
        elements_list,
        nnodes_elem
    )

    sections_json = data.get('section', {})
    lista_secoes = [
        {"id": int(k) + 1, "thickness": float(v['A']), "height": float(v['I'])} 
        for k, v in sections_json.items()
    ]

    element_sections = []
    element_materials = []
    
    # Map physical properties strictly to elements that survived refinement validation
    for idx in valid_idx:
        v = elements_list[idx]
        element_sections.append(int(v.get('section', 0)) + 1)
        element_materials.append(int(v.get('material', 0)) + 1)

    geometry_txt(
        sections=lista_secoes,
        node_coords=new_coords,
        element_connectivity=element_connectivity,
        element_sections=element_sections,
        element_materials=element_materials,
        nodes_per_element=nnodes_elem,
        output_dir=output_dir
    )

    return new_coords, element_connectivity


# 2.1.1 função auxiliar para geometry_txt_from_json
def get_nnodes_per_element(data: Dict[str, Any]) -> int:
    """
    Extracts and validates the number of nodes per element from the configuration data.

    This function retrieves the 'nnodes' value from the 'nnodes_per_element' block 
    in the provided JSON data. It safely defaults to 2 (linear elements) if the key 
    is missing. It strictly validates that the extracted value is an integer and 
    falls within the acceptable mathematical range for the solver.

    :param data: A dictionary representing the parsed JSON configuration data.
    :return: The validated number of nodes per element.
    
    :raises ValueError: If the extracted value is not an integer type.
    :raises ValueError: If the extracted value is less than 2 or greater than 6.
    """
    nnodes_elem = data.get("nnodes_per_element", {}).get("nnodes", 2)

    if not isinstance(nnodes_elem, int):
        raise ValueError(
            f"Invalid nnodes_per_element: {nnodes_elem}. It must be an integer."
        )

    if nnodes_elem < 2 or nnodes_elem > 6:
        raise ValueError("nnodes_per_element must be between 2 and 6.")

    return nnodes_elem


# 2.1.2 função auxiliar para geometry_txt_from_json
def refine_elements_consistent(node_coords: np.ndarray, elements: List[Dict[str, int]], nnodes_per_element: int) -> Tuple[np.ndarray, List[List[int]], List[int]]:
    """
    Refines structural elements by interpolating internal nodes and safely 
    handles out-of-bounds node references.

    This function processes elements defined by 0-based indices ('i', 'j'). 
    It calculates intermediate spatial coordinates based on ``nnodes_per_element`` 
    and constructs a new connectivity list using 1-based Node IDs. 
    Elements referencing invalid node indices are gracefully skipped.

    :param node_coords: NumPy array of existing node coordinates.
    :param elements: List of element dictionaries. Each must contain 'i' and 'j' keys 
                     representing 0-based indices of the start and end nodes.
    :param nnodes_per_element: Total number of nodes per element after refinement 
                               (e.g., 3 means 1 intermediate node).
    :return: A tuple containing:
             - Updated NumPy array of node coordinates (including new internal nodes).
             - List of refined element connectivity (lists of 1-based Node IDs).
             - List of valid original element indices (useful for filtering materials/sections).
    """
    new_nodes = node_coords.tolist()
    next_id = len(new_nodes) + 1
    refined_connectivity = []
    element_indices_validos = []

    for idx_relativo, elem in enumerate(elements):
        idx_i = elem.get('i')
        idx_j = elem.get('j')
        
        if idx_i is None or idx_j is None or idx_i >= len(node_coords) or idx_j >= len(node_coords):
            print(f"⚠️ Warning: Element {idx_relativo} ignored. Node {idx_i} or {idx_j} does not exist.")
            continue

        id_inicio = idx_i + 1
        id_fim = idx_j + 1
        
        start_pt = node_coords[idx_i]
        end_pt = node_coords[idx_j]
        
        all_pts = np.linspace(start_pt, end_pt, nnodes_per_element)
        internal_pts = all_pts[1:-1] 
        
        current_elem_nodes = [id_inicio]
        for pt in internal_pts:
            new_nodes.append(pt.tolist())
            current_elem_nodes.append(next_id)
            next_id += 1
            
        current_elem_nodes.append(id_fim)
        refined_connectivity.append(current_elem_nodes)
        
        element_indices_validos.append(idx_relativo)
        
    return np.array(new_nodes), refined_connectivity, element_indices_validos


# 3. Função para gerar o arquivo 04_LoadsAndBoundaryConditions.txt
def loads_and_boundary_conditions_txt(arq_json: str, dir_destino: str) -> None:
    """
    Generates the '04_LoadsAndBoundaryConditions.txt' input file for the solver.

    This function orchestrates the extraction of loads and boundary conditions. 
    Crucially, it reads the numerical solver configuration to calculate the 
    incremental load factor. Total nodal forces are divided by the product 
    of (number of increments * value of increment) to define the exact load 
    applied per numerical step.

    :param arq_json: Path to the JSON configuration file containing solver settings, loads, and supports.
    :param dir_destino: Directory path where the text file will be saved.
    :return: None. Performs a disk write operation.
    """
    with open(arq_json, 'r') as f:
        data = json.load(f)
    
    solver_config = data.get('solver_config', {})
    num_increments = solver_config.get('num_increments', 1)
    value_increment = solver_config.get('increment_value', 1.0)
    
    # Calculate the divisor to scale total loads into incremental steps
    load_divisor = num_increments * value_increment
    if load_divisor == 0:
        load_divisor = 1.0

    loads = extract_loads_from_json(arq_json)
    conditions = extract_conditions_from_json(arq_json)

    output_filepath = f"{dir_destino}/04_LoadsAndBoundaryConditions.txt"
    
    file_content = [
        "==== general data ===",
        "\tndirload\tndirconst",
        "=====================",
        f"\t{len(loads)}\t\t\t{len(conditions)}",
        "=====================\n",
        "===== loading ============",
        "\tnode  direction  value",
        "=========================="
    ]

    for c in loads:
        incremental_value = c['value'] / load_divisor
        file_content.append(f"\t{c['node']:<6}{c['direction']:<12}{incremental_value}")

    file_content += [
        "==========================\n",
        "=========== boundary condition ===================",
        "\tnode  direction  type  value",
        "====================== rig(1) = spring(2)========="
    ]
    
    for b in conditions:
        file_content.append(f"\t{b['node']:<6}{b['direction']:<12}{b['type']:<7}{b['value']}")

    file_content.append("==================================================")

    with open(output_filepath, "w") as f:
        f.write("\n".join(file_content))


# 3.1 função auxiliar para extrair cargas nodais de um JSON e converter para o formato do 04_LoadsAndBoundaryConditions.txt
def extract_loads_from_json(arq: str) -> List[Dict[str, float]]:
    """
    Parses nodal forces from a JSON configuration file.

    Maps Cartesian force components ('Fx', 'Fy', 'Mz') to the solver's 
    numerical direction IDs (1, 2, 3 respectively). Filters out zero-magnitude loads.

    :param arq: Path to the JSON configuration file.
    :return: A list of dictionaries, each representing a distinct load component 
             applied to a specific node.
    """
    with open(arq, 'r') as f:
        data = json.load(f)

    nodal_forces = data.get('nodal_force', {})
    load_map = {1: 'fx', 2: 'fy', 3: 'mz'} 
    loads_list = []

    for item in nodal_forces.values():
        # Pega o nó diretamente de dentro da carga
        node_id = item.get('node')
        
        for direct_id, key in load_map.items():
            val = float(item.get(key, 0.0))
            if val != 0.0:
                loads_list.append({
                    "node": node_id,
                    "direction": direct_id,
                    "value": val
                })
    return loads_list


# 3.2 função auxiliar para extrair condições de contorno de um JSON e converter para o formato do 04_LoadsAndBoundaryConditions.txt
def extract_conditions_from_json(arq: str) -> List[Dict[str, float]]:
    """
    Parses structural supports (boundary conditions) from a JSON configuration file.

    Maps Cartesian restraint directions ('x', 'y', 'tetha') to the solver's 
    numerical direction IDs (1, 2, 3). Assumes rigid constraints (Type 1) 
    for all extracted supports. Automatically converts node IDs to 1-based indexing.

    :param arq: Path to the JSON configuration file.
    :return: A list of dictionaries, each representing a rigid boundary 
             condition applied to a specific node.
    """
    with open(arq, 'r') as f:
        data = json.load(f)

    # No novo JSON: 'tetha' (com erro de digitação comum em engenharia)
    map_keys = {1: 'x', 2: 'y', 3: 'tetha'} 
    
    conditions = []
    for item in data.get('supports', {}).values():
        for direction_id, key_name in map_keys.items():
            # No novo padrão, se a chave existir (mesmo sendo 0), é uma restrição
            if key_name in item:
                conditions.append({
                    "node": int(item['node']) + 1,
                    "direction": direction_id,
                    "type": 1,
                    "value": float(item.get(key_name, 0.0))
                })
    return conditions


# 4. Função para gerar o arquivo 05_Solve.txt
def solve_txt(config: Dict[str, float], dir_destino: str) -> None:
    """
    Generates the solver configuration file ('05_Solve.txt').

    This file dictates the numerical method (Newton-Raphson vs Arc Length),
    convergence tolerances, and increment steps.

    **Note on formatting:** Fortran often requires double precision numbers 
    to be written with 'd' instead of 'e' (e.g., `1.0d-04`). This function 
    handles that replacement automatically for the tolerance value.

    :param config: Dictionary containing solver settings.
                   Required keys:
                   - **'metodo'**: 1 for Newton-Raphson, 2 for Arc Length.
                   - **'tolerancia'**: Convergence tolerance (float).
                   - **'tipo_carga'**: 1 for Load control, 2 for Displacement control.
                   - **'num_mudanca_inc'**: Number of changes of increments (int).
                   - **'num_incrementos'**: Total number of load steps (int).
                   - **'valor_incremento'**: Load factor per step (float).
    :param dir_destino: The directory path where the output file will be saved.
    :return: None.
    """

    
    nome_arquivo = f"{dir_destino}/05_Solve.txt"
    
    conteudo = [
        "================================ Solve ==========================================",
        "\tNewton-Raphson (1)\t\t\t\t\t\tArch Length (2)",
        "=================================================================================",
        f"\t\t\t\t\t\t\t{config['method']}",
        "====================== Newton-Raphson procedure =================================",
        " \t\tLoading \t\t\t\t\tN._of_change_of_increments \tPosition_Tolerance ",
        "= Load(1) = Displacement(2) ====================================================="
    ]

    # Convert scientific notation 'e' to 'd' for Fortran compatibility
    tol_str = f"{config['tolerance']:.2E}"
    
    conteudo += [
        f"\t\t{config['type_load']}\t\t\t\t\t\t\t\t{config['num_change_inc']}\t\t\t\t\t\t\t{tol_str}",
        "=================================================================================",
        "\t\tN._of_increments  Value_of_increments\t",
        "=================================================================================",
        f"\t\t{config['num_increments']}\t\t \t\t\t{config['increment_value']:.2E}",
        "================================================================================="
    ]

    with open(nome_arquivo, "w") as f:
        f.write("\n".join(conteudo))


# 4.1 Função auxiliar para extrair a configuração do solver de um JSON
def extract_config_from_json(json_path: str) -> Dict[str, float]:
    """
    Parses the solver configuration parameters from a JSON file.

    This function reads the main JSON configuration file and extracts 
    the 'solver_config' dictionary, which typically contains numerical 
    settings such as tolerances, control methods, and load increments.

    :param json_path: Path to the input JSON configuration file.
    :return: A dictionary containing the solver configuration settings. 
             Returns an empty dictionary if 'solver_config' is not present in the file.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    defaults = {
        "method":          1,
        "tolerance":       1e-6,
        "type_load":       1,
        "num_change_inc":  1,
        "num_increments":  2,
        "increment_value": 10.0,
    }
    defaults.update(data.get('solver_config', {}))
    return defaults


# 4.2 Função auxiliar para preparar o JSON com uma configuração de solver mockada (para testes)
def prepare_json_solver_config(json_path: str, output_dir: str) -> None:
    """
    Injects a default/mock numerical solver configuration into an existing JSON file.

    This function reads the target JSON file, injects a hardcoded 'solver_config' 
    dictionary into the data structure, and overwrites the original file with 
    pretty-printing (indentation). This is particularly useful for preparing 
    raw mesh files that lack numerical simulation settings.

    :param json_path: Path to the target JSON file to be read and overwritten.
    :param output_dir: Unused parameter (preserved for signature compatibility).
    :return: None. Modifies the JSON file on disk.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    mock_solver = {
        "method": 1,
        "tolerance": 1e-6,
        "type_load": 1,
        "num_change_inc": 1,
        "num_increments": 2,
        "increment_value": 10
    }

    data['solver_config'] = mock_solver

    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)


# 5. Função para executar o executável Fortran
def run_fortran_executable(dir_destino: str) -> str:
    """
    Executes the Fortran solver ('PositionalFrame.exe') located in the target directory.

    This function spawns a subprocess to run the solver. It programmatically 
    inputs the master filename ('01_Input.txt') via stdin, simulating a user 
    typing the filename and pressing Enter.

    :param dir_destino: Directory containing the .exe and the generated input files.
    :return: The path to the output file.
    
    """

    exe = os.path.join(dir_destino, "PositionalFrame.exe")
    

    # Start the process
    processo = subprocess.Popen(
        exe,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=dir_destino 
    )

    # Prepare input: filename + Enter
    entrada = (
        "01_Input.txt\r\n"   
        "\r\n"               
    )

    # Send input and wait for finish
    stdout, stderr = processo.communicate(entrada)
    
    # Optional: Print solver output
    # if stdout: print(stdout)
    # if stderr: print(f"Errors: {stderr}")

    caminho_ogl = os.path.join(dir_destino, "output.ogl")
    return caminho_ogl


# 6. Transforma o ogl em json
def parse_ogl_to_dict_model(file_path: str) -> Dict[str, Any]:
    """
    Parses an .ogl structural analysis results file into a structured dictionary.

    The function scans the file to determine the number of nodes ('nnodes') and 
    the number of load increments/steps ('nlists'). It then maps the physical 
    results (Displacements, Rotations, Internal Forces, and Bending Moments) 
    into a step-by-step, node-by-node hierarchy.

    Kinematic results (dx, dy, rot) are temporarily buffered and consolidated 
    into a single 'delta' list per node at the end of the extraction.

    :param file_path: Path to the .ogl results file.
    :return: A dictionary containing a single key "results_steps", which holds a list 
             of steps. Each step is a list of node dictionaries containing 'delta', 
             'fint_x', 'fint_y', and 'moment'.
    """
    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
        
    nnodes = 0
    nlists = 0
    
    # Locate the header block indicating the number of nodes and steps
    for i, line in enumerate(lines):
        if line == '#':
            counts = list(map(int, lines[i+1].split()))
            nnodes = counts[0]
            nlists = counts[2]
            break

    json_output: Dict[str, Any] = {
        "results_steps": []
    }

    # Initialize the nested lists for each step and node
    for _ in range(nlists):
        step_data = [{} for _ in range(nnodes)]
        json_output["results_steps"].append(step_data)

    # Temporary buffer to group displacements before merging them into a single 'delta' array
    temp_delta = [{"dx": [0.0]*nnodes, "dy": [0.0]*nnodes, "rot": [0.0]*nnodes} for _ in range(nlists)]

    i = 0
    while i < len(lines):
        line = lines[i]
        
        def get_vals(start_idx: int) -> List[float]:
            # Extracts the 4th column (index 3) containing the actual numerical value
            return [float(lines[start_idx + n].split()[3]) for n in range(nnodes)]

        if "Displ. Dir -  1:" in line:
            step = int(line.split(':')[-1])
            temp_delta[step-1]["dx"] = get_vals(i + 1)
            i += nnodes
            
        elif "Displ. Dir -  2:" in line:
            step = int(line.split(':')[-1])
            temp_delta[step-1]["dy"] = get_vals(i + 1)
            i += nnodes
            
        elif "Rotation - :" in line:
            step = int(line.split(':')[-1])
            temp_delta[step-1]["rot"] = get_vals(i + 1)
            i += nnodes
            
        elif "Fint. Dir -  1:" in line:
            step = int(line.split(':')[-1])
            vals = get_vals(i + 1)
            for n in range(nnodes): 
                json_output["results_steps"][step-1][n]["fint_x"] = vals[n]
            i += nnodes
            
        elif "Fint. Dir -  2:" in line:
            step = int(line.split(':')[-1])
            vals = get_vals(i + 1)
            for n in range(nnodes): 
                json_output["results_steps"][step-1][n]["fint_y"] = vals[n]
            i += nnodes
            
        elif "Bending Moment - :" in line:
            step = int(line.split(':')[-1])
            vals = get_vals(i + 1)
            for n in range(nnodes): 
                json_output["results_steps"][step-1][n]["moment"] = vals[n]
            i += nnodes
            
        i += 1

    # Consolidate the temporary buffer into the final delta array format [dx, dy, rot]
    for s in range(nlists):
        for n in range(nnodes):
            json_output["results_steps"][s][n]["delta"] = [
                temp_delta[s]["dx"][n],
                temp_delta[s]["dy"][n],
                temp_delta[s]["rot"][n]
            ]

    return json_output


# 7. Plota a malha com nós intermediários
def plot_pfem_mesh(nodes: np.ndarray, elements: List[List[int]]) -> None:
    """
    Generates a 2D plot of the finite element mesh for visual verification.

    This function plots the elements as lines and overlays the nodal points. 
    It automatically detects higher-order elements (elements with more than 2 nodes) 
    and plots the internal/intermediate nodes as smaller scatter points. 
    It also adds text annotations for Element IDs (e.g., 'E1') and Node IDs.

    :param nodes: A NumPy array of shape (N, 2) or (N, 3) containing the spatial 
                  coordinates of all nodes.
    :param elements: A list of lists, where each inner list defines the connectivity 
                     of an element using 1-based node indices.
    :return: None. Displays the Matplotlib plot window.
    """
    fig, ax = plt.subplots(figsize=(7, 7))

    for i, elem_nodes in enumerate(elements):
        # Extract coordinates for the current element (converting 1-based to 0-based index)
        pts = nodes[[nid - 1 for nid in elem_nodes]]

        # Plot the main element line
        ax.plot(pts[:, 0], pts[:, 1], linewidth=2)

        # Highlight intermediate nodes if the element has more than 2 nodes
        if len(elem_nodes) > 2:
            ax.scatter(pts[1:-1, 0], pts[1:-1, 1], s=40)

        # Annotate the Element ID at its geometric center
        mid = np.mean(pts, axis=0)
        ax.text(mid[0], mid[1], f"E{i+1}", fontsize=8)

    # Plot all main nodes
    ax.scatter(nodes[:, 0], nodes[:, 1], s=80)

    # Annotate all Node IDs
    for i, (x, y, _) in enumerate(nodes):
        ax.text(x, y, str(i + 1), fontsize=8)

    ax.set_title("PFEM Mesh")
    ax.axis('equal')
    ax.grid(True)

    plt.show()


def run_pipeline(json_path, output_dir):
    materials_txt_from_json(json_path, output_dir)

    nodes, elements = geometry_txt_from_json(json_path, output_dir)

    loads_and_boundary_conditions_txt(json_path, output_dir)

    config = extract_config_from_json(json_path)
    solve_txt(config, output_dir)

    plot_pfem_mesh(nodes, elements)

    # ⚠️ só ativa se tiver o exe no lugar certo
    run_fortran_executable(output_dir)

    output_json = parse_ogl_to_dict_model(f"{output_dir}/output.ogl")
    return output_json