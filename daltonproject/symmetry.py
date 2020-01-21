import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
from qcelemental import periodictable

SUPERGROUPS = {
    'Cs': ['Cs', 'C3h', 'C5h', 'C7h', 'C9h', 'C11h', 'C13h', 'C15h', 'C17h', 'C19h'],
    'C3v': ['C3v', 'C5v', 'C7v', 'C9v', 'C11v', 'C13v', 'C15v', 'C17v', 'C19v'],
    'C2': ['C2', 'C4', 'C6', 'C8', 'C10', 'C12', 'C14', 'C16', 'C18', 'C20', 'S4', 'S8', 'S12', 'S16', 'S20'],
    'D3': ['D3', 'D5', 'D7', 'D9', 'D11', 'D13', 'D15', 'D17', 'D19'],
    'Ci': ['Ci', 'S6', 'S10', 'S14', 'S18'],
    'C2v': [
        'C2v', 'C4v', 'C6v', 'C8v', 'C10v', 'C12v', 'C14v', 'C16v', 'C18v', 'C20v', 'D2d', 'D4d', 'D6d', 'D8d',
        'D10d', 'D12d', 'D14d', 'D16d', 'D18d', 'D20d', 'Coov'
    ],
    'D3h': ['D3h', 'D5h', 'D7h', 'D9h', 'D11h', 'D13h', 'D15h', 'D17h', 'D19h'],
    'C2h': ['C2h', 'C4h', 'C6h', 'C8h', 'C10h', 'C12h', 'C14h', 'C16h', 'C18h', 'C20h'],
    'D3d': ['D3d', 'D5d', 'D7d', 'D9d', 'D11d', 'D13d', 'D15d', 'D17d', 'D19d'],
    'D2': ['D2', 'D4', 'D6', 'D8', 'D10', 'D12', 'D14', 'D16', 'D18', 'D20', 'T', 'Td', 'O', 'I'],
    'D2h':
    ['D2h', 'D4h', 'D6h', 'D8h', 'D10h', 'D12h', 'D14h', 'D16h', 'D18h', 'D20h', 'Th', 'Oh', 'Ih', 'Dooh', 'K'],
    'C1': ['C1', 'C3', 'C5', 'C7', 'C9', 'C11', 'C13', 'C15', 'C17', 'C19'],
}
# C1 are point groups that will be represented as C1 in Dalton.


class SymmetryAnalysis:
    """Class for determining the symmetry of a molecule.

    Attributes:
      symmetry_threshold (float): Threshold for determination of symmetry.
                                  Default is 1e-3.
      max_rotations (int): Maximum order of rotation to be checked for.
                           Default and maximum value is 20.
      xyz (np.ndarray): Cartesian coordinates of molecule.
      symmetry_elements (Dict[str, np.ndarray]): Symmetry elements of molecule.
    """
    def __init__(self,
                 elements: List[str],
                 xyz: np.ndarray,
                 symmetry_threshold: float = 1e-3,
                 labels: Optional[List[str]] = None) -> None:
        """Initialize SymmetryAnalysis class.

        Args:
          elements: Elements.
          xyz: Cartesian coordinates of the atoms.
          symmetry_threshold: Geometrical threshold for detection of symmetry.
        """
        self.symmetry_threshold = symmetry_threshold
        self.max_rotation_order = 20
        self.same_axis_threshold = 1e-3
        self.mass = np.array([periodictable.to_mass(element) for element in elements])
        if labels is not None:
            self.labels = labels
        else:
            self.labels = copy.deepcopy(self.mass)
        self.symmetry_elements: Dict[str, np.ndarray] = {}
        # Move molecule to center of mass.
        self._xyz = xyz
        self._xyz = self._xyz - self._calculate_center_of_mass()

        self.moments_of_inertia = self._calculate_moment_of_inertia_tensor()
        self.principal_moment_of_inertia = self._calculate_principal_axes_of_inertia()
        self.point_group = ''
        self.principal_axis_order = 0

    def find_symmetry(self) -> Tuple[np.ndarray, str]:
        """Find the symmetry of the molecule.

        Returns:
          Coordinates and point group of the molecule
        """
        # ---------------------------------------------------------------------------------------------
        # Check if the molecule is in a special symmetry class based in the principal axis of inertia.
        # ---------------------------------------------------------------------------------------------
        self.special_group = False
        self.special_group_type = 0
        if abs(np.mean(self.principal_moment_of_inertia[0])) > 1e-6:
            relative_principal_moment_of_inertia = self.principal_moment_of_inertia[0] / np.mean(
                self.principal_moment_of_inertia[0])
        else:
            relative_principal_moment_of_inertia = self.principal_moment_of_inertia[0]
        if abs(relative_principal_moment_of_inertia[0]) < self.symmetry_threshold or abs(
                relative_principal_moment_of_inertia[1]) < self.symmetry_threshold or abs(
                    relative_principal_moment_of_inertia[2]) < self.symmetry_threshold:
            # linear or sphere.
            self.special_group = True
            self.special_group_type = 1
        elif abs(relative_principal_moment_of_inertia[0] -
                 relative_principal_moment_of_inertia[1]) < self.symmetry_threshold and abs(
                     relative_principal_moment_of_inertia[0] -
                     relative_principal_moment_of_inertia[2]) < self.symmetry_threshold:
            # Td, Th, T, Oh, Ih, I or O.
            self.special_group = True
            self.special_group_type = 2
        # ----------------------------------------------------------------------------------------------------------
        # Grouping the atoms such that only atoms with same label and same distance to origin is in the same group.
        # ----------------------------------------------------------------------------------------------------------
        self.atom_groups = {}
        distances_list = []
        labels_list = []
        group_counter = 0
        for i, coordinates in enumerate(self._xyz):
            distances_to_origin = np.sum(coordinates**2)**0.5
            if i == 0:
                # The first one is never in an existing group, and the lists need at least one value to be able to run the rest of the grouping.
                self.atom_groups[group_counter] = [coordinates]
                labels_list.append(self.labels[i])
                distances_list.append(distances_to_origin)
                group_counter += 1
            elif np.any(np.abs(np.array(distances_list) - distances_to_origin) < self.symmetry_threshold):
                idx = np.argmin(np.abs(np.array(distances_list) - distances_to_origin))
                if self.labels[i] == labels_list[idx]:
                    self.atom_groups[idx].append(coordinates)
                else:
                    self.atom_groups[group_counter] = [coordinates]
                    labels_list.append(self.labels[i])
                    distances_list.append(distances_to_origin)
                    group_counter += 1
            else:
                self.atom_groups[group_counter] = [coordinates]
                labels_list.append(self.labels[i])
                distances_list.append(distances_to_origin)
                group_counter += 1
        # --------------------------------------
        # Check if the molecule have inversion.
        # --------------------------------------
        self.inversion = self._check_inversion()
        if self.inversion:
            self.symmetry_elements['inversion'] = True
        # ----------------------------
        # Check for proper rotations.
        # ----------------------------
        self._find_proper_rotations()
        self._assign_proper_rotations_symmetry_elements()
        # ------------------------------
        # Check for improper rotations.
        # ------------------------------
        self._find_improper_rotations()
        self._assign_improper_rotations_symmetry_elements()
        # -----------------------
        # Check for reflections.
        # -----------------------
        self._find_reflections()
        self._assign_reflections_symmetry_elements()
        # --------------------
        # Assign point group.
        # --------------------
        self._assign_point_group()
        return self._xyz, self.point_group

    def _assign_point_group(self) -> None:
        """Assigns the point group of the molecule.
        """
        # ---------------------------
        # If special symmetry group.
        # ---------------------------
        if len(self._xyz) == 1:
            self.point_group = 'K'
        elif self.special_group:
            if self.special_group_type == 1:
                if len(self.symmetry_elements['C' + str(self.max_rotation_order)]) == 1 and len(
                        self.symmetry_elements['sigma_h']) == 1:
                    assert len(self.symmetry_elements['C' + str(self.max_rotation_order)]) == 1
                    assert len(self.symmetry_elements['S' + str(2 * self.max_rotation_order)]) == 1
                    assert len(self.symmetry_elements['sigma_h']) == 1
                    assert self.inversion
                    self.point_group = 'Dooh'
                elif len(self.symmetry_elements['C' + str(self.max_rotation_order)]) == 1:
                    assert len(self.symmetry_elements['C' + str(self.max_rotation_order)]) == 1
                    assert not self.inversion
                    assert len(self.improper_rotation_list) == 0
                    self.point_group = 'Coov'
            elif self.special_group_type == 2:
                if len(self.symmetry_elements['C2']) == 3 and len(self.symmetry_elements['C3']) == 4 and len(
                        self.symmetry_elements['sigma_h']) == 3:
                    assert len(self.symmetry_elements['C2']) == 3
                    assert len(self.symmetry_elements['C3']) == 4
                    assert len(self.symmetry_elements['sigma_h']) == 3
                    assert self.inversion
                    assert len(self.symmetry_elements['S6']) == 4
                    self.point_group = 'Th'
                elif len(self.symmetry_elements['C2']) == 3 and len(self.symmetry_elements['C3']) == 4 and len(
                        self.symmetry_elements['sigma_d']) == 6:
                    assert len(self.symmetry_elements['C2']) == 3
                    assert len(self.symmetry_elements['C3']) == 4
                    assert len(self.symmetry_elements['sigma_d']) == 6
                    assert len(self.symmetry_elements['S4']) == 3
                    assert not self.inversion
                    self.point_group = 'Td'
                elif len(self.symmetry_elements['C2']) == 3 and len(self.symmetry_elements['C3']) == 4:
                    assert len(self.symmetry_elements['C2']) == 3
                    assert len(self.symmetry_elements['C3']) == 4
                    assert not self.inversion
                    assert len(self.reflection_list) == 0
                    assert len(self.improper_rotation_list) == 0
                    self.point_group = 'T'
                elif len(self.symmetry_elements['C2']) == 6 and len(self.symmetry_elements['C3']) == 4 and len(
                        self.symmetry_elements['C4']) == 3 and len(self.symmetry_elements['sigma_d']) == 3:
                    assert len(self.symmetry_elements['C2']) == 6
                    assert len(self.symmetry_elements['C3']) == 4
                    assert len(self.symmetry_elements['C4']) == 3
                    assert self.inversion
                    assert len(self.symmetry_elements['S4']) == 3
                    assert len(self.symmetry_elements['S6']) == 4
                    assert len(self.symmetry_elements['sigma_d']) == 3
                    assert len(self.symmetry_elements['sigma_h']) == 6
                    self.point_group = 'Oh'
                elif len(self.symmetry_elements['C2']) == 6 and len(self.symmetry_elements['C3']) == 4 and len(
                        self.symmetry_elements['C4']) == 3:
                    assert len(self.symmetry_elements['C2']) == 6
                    assert len(self.symmetry_elements['C3']) == 4
                    assert len(self.symmetry_elements['C4']) == 3
                    assert not self.inversion
                    assert len(self.reflection_list) == 0
                    assert len(self.improper_rotation_list) == 0
                    self.point_group = 'O'
                elif len(self.symmetry_elements['C2']) == 15 and len(self.symmetry_elements['sigma_h']) == 15:
                    assert len(self.symmetry_elements['C2']) == 15
                    assert len(self.symmetry_elements['C3']) == 10
                    assert len(self.symmetry_elements['C5']) == 6
                    assert self.inversion
                    assert len(self.symmetry_elements['S6']) == 10
                    assert len(self.symmetry_elements['S10']) == 6
                    assert len(self.symmetry_elements['sigma_h']) == 15
                    self.point_group = 'Ih'
                elif len(self.symmetry_elements['C2']) == 15:
                    assert len(self.symmetry_elements['C2']) == 15
                    assert len(self.symmetry_elements['C3']) == 10
                    assert len(self.symmetry_elements['C5']) == 6
                    assert not self.inversion
                    assert len(self.reflection_list) == 0
                    assert len(self.improper_rotation_list) == 0
                    self.point_group = 'I'
        # ---------------------------------------
        # If lower symmetry group, Ci, Cs or C1.
        # ---------------------------------------
        elif len(self.proper_rotation_list) == 0 and len(self.improper_rotation_list) == 0:
            if self.inversion:
                assert self.inversion
                self.point_group = 'Ci'
            elif len(self.reflection_list) == 1:
                assert len(self.reflection_list) == 1
                assert not self.inversion
                assert len(self.proper_rotation_list) == 0
                assert len(self.improper_rotation_list) == 0
                self.point_group = 'Cs'
            else:
                assert not self.inversion
                assert len(self.reflection_list) == 0
                assert len(self.proper_rotation_list) == 0
                assert len(self.improper_rotation_list) == 0
                self.point_group = 'C1'
        else:
            if len(self.symmetry_elements['C2p']) + len(self.symmetry_elements['C2pp']) == self.principal_axis_order:
                if len(self.symmetry_elements['sigma_h']) == 1:
                    if self.principal_axis_order % 2 == 0:
                        assert len(self.symmetry_elements['C2p']) == self.principal_axis_order // 2
                        assert len(self.symmetry_elements['C2pp']) == self.principal_axis_order // 2
                        assert self.inversion
                        assert len(self.symmetry_elements['sigma_v']) == self.principal_axis_order // 2
                        assert len(self.symmetry_elements['sigma_d']) == self.principal_axis_order // 2
                    else:
                        assert len(self.symmetry_elements['C2p']) == self.principal_axis_order
                        assert len(self.symmetry_elements['sigma_v']) == self.principal_axis_order
                        assert not self.inversion
                    assert len(self.symmetry_elements['C' + str(self.principal_axis_order)]) == 1
                    if self.principal_axis_order > 2:
                        assert len(self.symmetry_elements['S' + str(self.principal_axis_order)]) == 1
                    assert len(self.symmetry_elements['sigma_h']) == 1
                    self.point_group = 'D' + str(self.principal_axis_order) + 'h'
                elif len(self.symmetry_elements['sigma_d']) == self.principal_axis_order:
                    if self.principal_axis_order % 2 == 0:
                        assert len(self.symmetry_elements['C2p']) == self.principal_axis_order // 2
                        assert len(self.symmetry_elements['C2pp']) == self.principal_axis_order // 2
                        assert not self.inversion
                    else:
                        assert len(self.symmetry_elements['C2p']) == self.principal_axis_order
                        assert self.inversion
                    assert len(self.symmetry_elements['C' + str(self.principal_axis_order)]) == 1
                    assert len(self.symmetry_elements['S' + str(2 * self.principal_axis_order)]) == 1
                    assert len(self.symmetry_elements['sigma_d']) == self.principal_axis_order
                    self.point_group = 'D' + str(self.principal_axis_order) + 'd'
                else:
                    if self.principal_axis_order % 2 == 0:
                        assert len(self.symmetry_elements['C2p']) == self.principal_axis_order // 2
                        assert len(self.symmetry_elements['C2pp']) == self.principal_axis_order // 2
                    else:
                        assert len(self.symmetry_elements['C2p']) == self.principal_axis_order
                    assert len(self.symmetry_elements['C' + str(self.principal_axis_order)]) == 1
                    assert not self.inversion
                    assert len(self.reflection_list) == 0
                    assert len(self.improper_rotation_list) == 0
                    self.point_group = 'D' + str(self.principal_axis_order)
            else:
                if len(self.symmetry_elements['sigma_h']) == 1:
                    assert len(self.symmetry_elements['C' + str(self.principal_axis_order)]) == 1
                    assert len(self.symmetry_elements['sigma_h']) == 1
                    if self.principal_axis_order > 2:
                        assert len(self.symmetry_elements['S' + str(self.principal_axis_order)]) == 1
                        assert not self.inversion
                    else:
                        assert self.inversion
                        assert len(self.improper_rotation_list) == 0
                    self.point_group = 'C' + str(self.principal_axis_order) + 'h'
                elif len(self.symmetry_elements['sigma_v']) == self.principal_axis_order:
                    assert len(self.symmetry_elements['C' + str(self.principal_axis_order)]) == 1
                    assert len(self.symmetry_elements['sigma_v']) == self.principal_axis_order
                    assert not self.inversion
                    assert len(self.improper_rotation_list) == 0
                    self.point_group = 'C' + str(self.principal_axis_order) + 'v'
                elif 'S' + str(2 * self.principal_axis_order) in self.symmetry_elements:
                    assert len(self.symmetry_elements['C' + str(self.principal_axis_order)]) == 1
                    assert len(self.symmetry_elements['S' + str(2 * self.principal_axis_order)]) == 1
                    assert not self.inversion
                    assert len(self.reflection_list) == 0
                    self.point_group = 'S' + str(2 * self.principal_axis_order)
                else:
                    assert len(self.symmetry_elements['C' + str(self.principal_axis_order)]) == 1
                    assert not self.inversion
                    assert len(self.reflection_list) == 0
                    assert len(self.improper_rotation_list) == 0
                    self.point_group = 'C' + str(self.principal_axis_order)
        # If point group is D2d, the principal axis might be wrongly assigned.
        if self.point_group == 'D2d':
            # The principal axis is the one that is in both reflection planes.
            for i in range(len(self.proper_rotation_list)):
                axis = self.proper_rotation_list[i]
                if abs(np.dot(axis, self.symmetry_elements['sigma_d'][0])) < self.symmetry_threshold and abs(
                        np.dot(axis, self.symmetry_elements['sigma_d'][1])) < self.symmetry_threshold:
                    self.principal_axis = axis
                    break
            for i in range(len(self.proper_rotation_list)):
                axis = self.proper_rotation_list[i]
                if abs(axis[0] - self.principal_axis[0]) < self.same_axis_threshold and abs(
                        axis[1] - self.principal_axis[1]) < self.same_axis_threshold and abs(
                            axis[2] - self.principal_axis[2]) < self.same_axis_threshold:
                    self.secondary_axis = axis
                    break
                elif abs(axis[0] + self.principal_axis[0]) < self.same_axis_threshold and abs(
                        axis[1] + self.principal_axis[1]) < self.same_axis_threshold and abs(
                            axis[2] + self.principal_axis[2]) < self.same_axis_threshold:
                    self.secondary_axis = axis
                    break

    def _find_proper_rotations(self) -> None:
        """Find all proper rotation axes in molecule.
        """
        self.proper_rotation_list: List[np.ndarray] = []
        self.proper_rotation_orders: List[int] = []
        # ----------------------------
        # Rotation by principal axes.
        # ----------------------------
        for axis in self.principal_moment_of_inertia[1].T:
            # Rotation around principal_axis are the only one that can be above 2 for not the special point groups.
            if not self._check_if_axis_exist(axis, self.proper_rotation_list):
                rotation_order = self._check_proper_rotation(axis, np.arange(2, self.max_rotation_order + 1)[::-1])
                if rotation_order != 0:
                    self.proper_rotation_list.append(axis)
                    self.proper_rotation_orders.append(rotation_order)
        # -----------------------------------------
        # Rotation through single atom and origin.
        # -----------------------------------------
        unique_axes: List[np.ndarray] = []
        for group in self.atom_groups:
            for coordinate in self.atom_groups[group]:
                if np.max(np.abs(coordinate)) < self.same_axis_threshold:
                    # If atom is in origin.
                    continue
                axis = coordinate / np.sum(coordinate**2)**0.5
                if not self._check_if_axis_exist(axis, unique_axes):
                    unique_axes.append(axis)
        # ----------------------
        # Check all found axes.
        # ----------------------
        for i in range(len(unique_axes)):
            axis = unique_axes[i]
            if self._check_if_axis_exist(axis, self.proper_rotation_list):
                continue
            rotation_order = self._check_proper_rotation(axis, [2])
            if rotation_order != 0:
                self.proper_rotation_list.append(axis)
                self.proper_rotation_orders.append(rotation_order)
        # ---------------------------------------------------
        # Rotation through midpoint of two atoms and origin.
        # ---------------------------------------------------
        if self.special_group_type == 2:
            # Here the rotation order can be either 2 or 4.
            rotation_orders = [4, 2]
        else:
            rotation_orders = [2]
        unique_axes = []
        for group in self.atom_groups:
            for i, coordinate_i in enumerate(self.atom_groups[group][1:], 1):
                for coordinate_j in self.atom_groups[group][:i]:
                    axis = (coordinate_i + coordinate_j) / 2
                    if np.max(np.abs(axis)) < self.same_axis_threshold:
                        # The midpoint cannot be in origin.
                        continue
                    axis = axis / np.sum(axis**2)**0.5
                    if np.max(np.abs(axis)) < self.same_axis_threshold:
                        continue
                    if not self._check_if_axis_exist(axis, unique_axes):
                        unique_axes.append(axis)
        # ----------------------
        # Check all found axes.
        # ----------------------
        for i in range(len(unique_axes)):
            axis = unique_axes[i]
            if self._check_if_axis_exist(axis, self.proper_rotation_list):
                continue
            rotation_order = self._check_proper_rotation(axis, rotation_orders)
            if rotation_order != 0:
                self.proper_rotation_list.append(axis)
                self.proper_rotation_orders.append(rotation_order)
        if self.special_group_type == 2:
            is_T = False
            is_O = False
            # ------------------------------------------------------
            # Rotation through midpoint of three atoms and origin.
            # Find all unique axes through equal-lateral triangles.
            # ------------------------------------------------------
            unique_axes = []
            for group in self.atom_groups:
                for i, coordinate_i in enumerate(self.atom_groups[group][2:], 2):
                    for j, coordinate_j in enumerate(self.atom_groups[group][1:i], 1):
                        dist_ij = np.sum((coordinate_i - coordinate_j)**2)**0.5
                        for coordinate_k in self.atom_groups[group][0:j]:
                            dist_ik = np.sum((coordinate_i - coordinate_k)**2)**0.5
                            if abs(dist_ij - dist_ik) > self.symmetry_threshold:
                                # The sides of the triangle spanned by the three points must be even-sided.
                                continue
                            dist_jk = np.sum((coordinate_j - coordinate_k)**2)**0.5
                            if abs(dist_ij - dist_jk) > self.symmetry_threshold:
                                # The sides of the triangle spanned by the three points must be even-sided.
                                continue
                            axis = (coordinate_i + coordinate_j + coordinate_k) / 3
                            if np.max(np.abs(axis)) < self.same_axis_threshold:
                                # The midpoint cannot be in origin.
                                continue
                            axis = axis / np.sum(axis**2)**0.5
                            if np.max(np.abs(axis)) < self.same_axis_threshold:
                                continue
                            if not self._check_if_axis_exist(axis, unique_axes):
                                unique_axes.append(axis)
            # ----------------------
            # Check all found axes.
            # ----------------------
            for i in range(len(unique_axes)):
                axis = unique_axes[i]
                if self._check_if_axis_exist(axis, self.proper_rotation_list):
                    continue
                rotation_order = self._check_proper_rotation(axis, [3])
                if rotation_order != 0:
                    self.proper_rotation_list.append(axis)
                    self.proper_rotation_orders.append(rotation_order)
            # Checking if the point group cannot be I or Ih,
            # then there is no point in looking for C5 axes.
            num_c3 = 0
            num_c2 = 0
            num_c4 = 0
            for i in range(len(self.proper_rotation_list)):
                if self.proper_rotation_orders[i] == 3:
                    num_c3 += 1
                elif self.proper_rotation_orders[i] == 2:
                    num_c2 += 1
                elif self.proper_rotation_orders[i] == 4:
                    num_c4 += 1
            if num_c3 == 4 and num_c2 == 3:
                is_T = True
            if num_c4 == 3:
                is_O = True
            # ---------------------------------------------------------------------------------------------
            # Rotation through midpoint of five atoms and origin.
            # Four atoms are not needed, since these axis are all found considering midpoint of two atoms.
            # ---------------------------------------------------------------------------------------------
            if not is_T and not is_O:
                unique_axes = []
                for group in self.atom_groups:
                    for i, coordinate_i in enumerate(self.atom_groups[group][4:], 4):
                        for j, coordinate_j in enumerate(self.atom_groups[group][3:i], 3):
                            dist_ij = np.sum((coordinate_i - coordinate_j)**2)**0.5
                            # max_dist is the diagonal distance of a regular pentagon.
                            # (1 + np.sqrt(5)) / 2 = 1.618033988749895
                            max_dist = 1.618033988749895 * dist_ij
                            for k, coordinate_k in enumerate(self.atom_groups[group][2:j], 2):
                                dist_ik = np.sum((coordinate_i - coordinate_k)**2)**0.5
                                if dist_ik > max_dist:
                                    continue
                                dist_jk = np.sum((coordinate_j - coordinate_k)**2)**0.5
                                if dist_jk > max_dist:
                                    continue
                                # When three points are known, the three diagonal and the height can be determined from the side length.
                                side_lenght = np.min([dist_ij, dist_ik, dist_jk])
                                # diagonal = (1 + np.sqrt(5)) / 2 * side_lenght = 1.618033988749895 * side_lenght
                                # height = np.sqrt(5 + 2 * np.sqrt(5)) / 2 * side_lengh = 1.5388417685876268 * side_lengh
                                valid_distances = np.array(
                                    [side_lenght, 1.618033988749895 * side_lenght, 1.5388417685876268 * side_lenght])
                                for l, coordinate_l in enumerate(self.atom_groups[group][1:k], 1):
                                    dist_il = np.sum((coordinate_i - coordinate_l)**2)**0.5
                                    if np.min(np.abs(valid_distances - dist_il) > self.symmetry_threshold):
                                        continue
                                    dist_jl = np.sum((coordinate_j - coordinate_l)**2)**0.5
                                    if np.min(np.abs(valid_distances - dist_jl) > self.symmetry_threshold):
                                        continue
                                    dist_kl = np.sum((coordinate_k - coordinate_l)**2)**0.5
                                    if np.min(np.abs(valid_distances - dist_kl) > self.symmetry_threshold):
                                        continue
                                    for coordinate_m in self.atom_groups[group][0:l]:
                                        dist_im = np.sum((coordinate_i - coordinate_m)**2)**0.5
                                        if np.min(np.abs(valid_distances - dist_im) > self.symmetry_threshold):
                                            continue
                                        dist_jm = np.sum((coordinate_j - coordinate_m)**2)**0.5
                                        if np.min(np.abs(valid_distances - dist_jm) > self.symmetry_threshold):
                                            continue
                                        dist_km = np.sum((coordinate_k - coordinate_m)**2)**0.5
                                        if np.min(np.abs(valid_distances - dist_km) > self.symmetry_threshold):
                                            continue
                                        dist_lm = np.sum((coordinate_l - coordinate_m)**2)**0.5
                                        if np.min(np.abs(valid_distances - dist_lm) > self.symmetry_threshold):
                                            continue
                                        axis = (coordinate_i + coordinate_j + coordinate_k + coordinate_l +
                                                coordinate_m) / 5
                                        if np.max(np.abs(axis)) < self.same_axis_threshold:
                                            continue
                                        axis = axis / np.sum(axis**2)**0.5
                                        if np.max(np.abs(axis)) < self.same_axis_threshold:
                                            continue
                                        if not self._check_if_axis_exist(axis, unique_axes):
                                            unique_axes.append(axis)
                # ----------------------
                # Check all found axes.
                # ----------------------
                for i in range(len(unique_axes)):
                    axis = unique_axes[i]
                    if self._check_if_axis_exist(axis, self.proper_rotation_list):
                        continue
                    rotation_order = self._check_proper_rotation(axis, [5])
                    if rotation_order != 0:
                        self.proper_rotation_list.append(axis)
                        self.proper_rotation_orders.append(rotation_order)

    def _find_improper_rotations(self) -> None:
        """Find all improper rotation axes in molecule.
        """
        self.improper_rotation_list: List[np.ndarray] = []
        self.improper_rotation_orders: List[int] = []
        # ----------------------------------
        # Rotation by proper rotation axes.
        # ----------------------------------
        for i in range(0, len(self.proper_rotation_list)):
            axis = self.proper_rotation_list[i]
            order_of_rotation = self.proper_rotation_orders[i]
            if not self._check_if_axis_exist(axis, self.improper_rotation_list):
                rotation_order = self._check_improper_rotation(axis, order_of_rotation)
                if rotation_order != 0:
                    self.improper_rotation_list.append(axis)
                    self.improper_rotation_orders.append(rotation_order)

    def _find_reflections(self) -> None:
        """Find all reflection planes in molecule.
        """
        unique_normal_vectors: List[np.ndarray] = []
        if self.special_group_type == 2:
            # -------------------------------------------------------------------------------
            # Reflection plane spanned by vector through single atom and origin and C2 axes.
            # -------------------------------------------------------------------------------
            for group in self.atom_groups:
                for coordinate in self.atom_groups[group]:
                    for C2_axis in self.symmetry_elements['C2']:
                        normal_vector = np.cross(coordinate, C2_axis)
                        if np.sum(normal_vector**2)**0.5 < self.same_axis_threshold:
                            continue
                        normal_vector = normal_vector / np.sum(normal_vector**2)**0.5
                        if not self._check_if_axis_exist(normal_vector, unique_normal_vectors):
                            unique_normal_vectors.append(normal_vector)
            # -----------------------------------------------------------------------------------------
            # Reflection plane spanned by vector through midpoint of two atoms and origin and C2 axes.
            # -----------------------------------------------------------------------------------------
            for group in self.atom_groups:
                for i, coordinate_i in enumerate(self.atom_groups[group][1:], 1):
                    for coordinate_j in self.atom_groups[group][0:i]:
                        axis = (coordinate_i + coordinate_j) / 2
                        if np.max(np.abs(axis)) < self.same_axis_threshold:
                            # If midpoint is in origin.
                            continue
                        # -----------------------------------------------------------------------------------------
                        # Reflection plane spanned by vector through midpoint of two atoms and origin and C2 axes.
                        # -----------------------------------------------------------------------------------------
                        for C2_axis in self.symmetry_elements['C2']:
                            normal_vector = np.cross(axis, C2_axis)
                            if np.sum(normal_vector**2)**0.5 < self.same_axis_threshold:
                                continue
                            normal_vector = normal_vector / np.sum(normal_vector**2)**0.5
                            if not self._check_if_axis_exist(normal_vector, unique_normal_vectors):
                                unique_normal_vectors.append(normal_vector)
        else:
            # --------------------------------------------
            # Principle axes of inertia as normal vector.
            # --------------------------------------------
            for normal_vector in self.principal_moment_of_inertia[1].T:
                if not self._check_if_axis_exist(normal_vector, unique_normal_vectors):
                    unique_normal_vectors.append(normal_vector)
            # --------------------------------------------------------------------------------
            # Reflection plane spanned by proper rotation axes and principal axes of inertia.
            # --------------------------------------------------------------------------------
            for i in range(0, len(self.proper_rotation_list)):
                for axis_j in self.principal_moment_of_inertia[1].T:
                    normal_vector = np.cross(self.proper_rotation_list[i], axis_j)
                    if np.sum(normal_vector**2)**0.5 < self.same_axis_threshold:
                        continue
                    normal_vector = normal_vector / np.sum(normal_vector**2)**0.5
                    if not self._check_if_axis_exist(normal_vector, unique_normal_vectors):
                        unique_normal_vectors.append(normal_vector)
            # -------------------------------------------------------------------------------------------------
            # Reflection plane spanned by vector through single atom and origin and principal axes of inertia.
            # -------------------------------------------------------------------------------------------------
            for group in self.atom_groups:
                for coordinate in self.atom_groups[group]:
                    if np.max(np.abs(coordinate)) < self.same_axis_threshold:
                        # If atom is in origin.
                        continue
                    for axis in self.principal_moment_of_inertia[1].T:
                        normal_vector = np.cross(coordinate, axis)
                        if np.sum(normal_vector**2)**0.5 < self.same_axis_threshold:
                            continue
                        normal_vector = normal_vector / np.sum(normal_vector**2)**0.5
                        if not self._check_if_axis_exist(normal_vector, unique_normal_vectors):
                            unique_normal_vectors.append(normal_vector)
            # -----------------------------------------------------------------------------------------------------------
            # Reflection plane spanned by vector through midpoint of two atoms and origin and principal axes of inertia.
            # -----------------------------------------------------------------------------------------------------------
            for group in self.atom_groups:
                for i, coordinate_i in enumerate(self.atom_groups[group][1:], 1):
                    for coordinate_j in self.atom_groups[group][0:i]:
                        axis = (coordinate_i + coordinate_j) / 2
                        if np.max(np.abs(axis)) < self.same_axis_threshold:
                            # If midpoint is in origin.
                            continue
                        for inertia_axis in self.principal_moment_of_inertia[1].T:
                            normal_vector = np.cross(axis, inertia_axis)
                            if np.sum(normal_vector**2)**0.5 < self.same_axis_threshold:
                                continue
                            normal_vector = normal_vector / np.sum(normal_vector**2)**0.5
                            if not self._check_if_axis_exist(normal_vector, unique_normal_vectors):
                                unique_normal_vectors.append(normal_vector)
        self.reflection_list = []
        for i in range(len(unique_normal_vectors)):
            normal_vector = unique_normal_vectors[i]
            reflection = self._check_reflection(normal_vector)
            if reflection:
                self.reflection_list.append(normal_vector)

    def _assign_proper_rotations_symmetry_elements(self) -> None:
        """Assign the symmetry element for all the found proper rotations.
        """
        # Using temporary list, so axis can be popped when assigned.
        tmp_proper_rotation_list = copy.deepcopy(self.proper_rotation_list)
        tmp_proper_rotation_orders = copy.deepcopy(self.proper_rotation_orders)
        # -------------------------------------------------------------------
        # Assigning principal axis.
        # The principal axis is the axis with the largest order of rotation.
        # -------------------------------------------------------------------
        largest_cn = 0
        largest_idx = -1
        self.principal_axis = [False]
        for i, order in enumerate(tmp_proper_rotation_orders):
            if order > largest_cn:
                largest_cn = order
                largest_idx = i
        if largest_idx != -1:
            self.principal_axis = tmp_proper_rotation_list[largest_idx]
            self.principal_axis_order = tmp_proper_rotation_orders[largest_idx]
            if not self.special_group:
                self.symmetry_elements['C' + str(largest_cn)] = [tmp_proper_rotation_list[largest_idx]]
                tmp_proper_rotation_list.pop(largest_idx)
                tmp_proper_rotation_orders.pop(largest_idx)
        # ---------------------------------------------------------------------------------------------
        # Assigning secondary axis.
        # The secondary is the C2 axis that is perpendicular to the principal axis.
        # If more than one perpendicular C2 exists, then it is the axis that goes through most atoms.
        # Here the atoms are projected down on the plane the per C2 axes live on.
        # ---------------------------------------------------------------------------------------------
        most_atoms = 0
        largest_idx = -1
        self.secondary_axis = [False]
        for i, axis in enumerate(tmp_proper_rotation_list):
            num_atoms = 0
            for coord in self._xyz:
                u, v, w = self.principal_axis
                if (u**2 + v**2)**0.5 > 1e-5:
                    projection_mat = np.array(
                        [[u * w / (u**2 + v**2)**0.5, v * w / (u**2 + v**2)**0.5, -((u**2 + v**2)**0.5)],
                         [-v / (u**2 + v**2)**0.5, u / (u**2 + v**2)**0.5, 0], [u, v, w]])
                    projected_coord = np.dot(projection_mat, coord)
                    projected_coord[2] = 0
                    projection_mat = np.array([[u * w / (u**2 + v**2)**0.5, -v / (u**2 + v**2)**0.5, u],
                                               [v * w / (u**2 + v**2)**0.5, u / (u**2 + v**2)**0.5, v],
                                               [-((u**2 + v**2)**0.5), 0, w]])
                    projected_coord = np.dot(projection_mat, projected_coord)
                else:
                    projected_coord = copy.deepcopy(coord)
                    projected_coord[2] = 0
                if np.sum(projected_coord**2)**0.5 > 1e-5:
                    atom_vec = projected_coord / np.sum(projected_coord**2)**0.5
                    if np.all(np.abs(axis - atom_vec) < self.same_axis_threshold):
                        num_atoms += 1
                    elif np.all(np.abs(axis + atom_vec) < self.same_axis_threshold):
                        num_atoms += 1
            if num_atoms > most_atoms:
                most_atoms = num_atoms
                largest_idx = i
        if largest_idx != -1:
            self.secondary_axis = tmp_proper_rotation_list[largest_idx]
            if not self.special_group:
                self.symmetry_elements['C2p'] = [tmp_proper_rotation_list[largest_idx]]
                tmp_proper_rotation_list.pop(largest_idx)
                tmp_proper_rotation_orders.pop(largest_idx)
        else:
            for i in range(len(tmp_proper_rotation_list)):
                if order == tmp_proper_rotation_orders[i]:
                    self.secondary_axis = tmp_proper_rotation_list[i]
                    if not self.special_group:
                        self.symmetry_elements['C2p'] = [tmp_proper_rotation_list[i]]
                        tmp_proper_rotation_list.pop(i)
                        tmp_proper_rotation_orders.pop(i)
                    break
        if not self.special_group:
            # -------------------------
            # Assign remaining C2 axes.
            # -------------------------
            if 'C2p' not in self.symmetry_elements:
                self.symmetry_elements['C2p'] = []
            self.symmetry_elements['C2pp'] = []
            for i in range(len(tmp_proper_rotation_list) - 1, -1, -1):
                if tmp_proper_rotation_orders[i] == 2:
                    C2p_check = False
                    for n in range(1, self.principal_axis_order):
                        rot_mat = self.get_rotation_matrix(self.principal_axis,
                                                           2 * np.pi * n / self.principal_axis_order)
                        axis = np.dot(rot_mat, tmp_proper_rotation_list[i])
                        if np.all(np.abs(axis - self.secondary_axis) < self.same_axis_threshold):
                            C2p_check = True
                            break
                        elif np.all(np.abs(axis + self.secondary_axis) < self.same_axis_threshold):
                            C2p_check = True
                            break
                    if C2p_check:
                        self.symmetry_elements['C2p'].append(tmp_proper_rotation_list[i])
                    else:
                        self.symmetry_elements['C2pp'].append(tmp_proper_rotation_list[i])
                    tmp_proper_rotation_list.pop(i)
                    tmp_proper_rotation_orders.pop(i)
        # -------------------------------
        # Assign remaining Cn axes, n>2.
        # Also n=2 if special group.
        # -------------------------------
        for i in range(len(tmp_proper_rotation_list) - 1, -1, -1):
            if 'C' + str(tmp_proper_rotation_orders[i]) not in self.symmetry_elements:
                self.symmetry_elements['C' + str(tmp_proper_rotation_orders[i])] = [tmp_proper_rotation_list[i]]
            else:
                self.symmetry_elements['C' + str(tmp_proper_rotation_orders[i])].append(tmp_proper_rotation_list[i])
            tmp_proper_rotation_list.pop(i)
            tmp_proper_rotation_orders.pop(i)
        assert len(tmp_proper_rotation_list) == 0

    def _assign_improper_rotations_symmetry_elements(self) -> None:
        """Assign the symmetry element for all the found improper rotations.
        """
        # Using temporary list, so axis can be popped when assigned.
        tmp_improper_rotation_list = copy.deepcopy(self.improper_rotation_list)
        tmp_improper_rotation_orders = copy.deepcopy(self.improper_rotation_orders)
        for i in range(len(tmp_improper_rotation_list) - 1, -1, -1):
            if 'S' + str(tmp_improper_rotation_orders[i]) not in self.symmetry_elements:
                self.symmetry_elements['S' + str(tmp_improper_rotation_orders[i])] = [tmp_improper_rotation_list[i]]
            else:
                self.symmetry_elements['S' + str(tmp_improper_rotation_orders[i])].append(
                    tmp_improper_rotation_list[i])
            tmp_improper_rotation_list.pop(i)
            tmp_improper_rotation_orders.pop(i)
        assert len(tmp_improper_rotation_list) == 0

    def _assign_reflections_symmetry_elements(self) -> None:
        """Assign the symmetry element for all the found reflections.
        """
        temp_reflection_list = copy.deepcopy(self.reflection_list)
        self.symmetry_elements['sigma_h'] = []
        self.symmetry_elements['sigma_d'] = []
        self.symmetry_elements['sigma_v'] = []
        if self.special_group and self.special_group_type == 2:
            # ----------------
            # Assign sigma_h.
            # ----------------
            for j in range(len(self.symmetry_elements['C2'])):
                for i in range(len(temp_reflection_list) - 1, -1, -1):
                    norm_vec = temp_reflection_list[i]
                    if np.all(np.abs(norm_vec - self.symmetry_elements['C2'][j]) < self.same_axis_threshold):
                        self.symmetry_elements['sigma_h'].append(norm_vec)
                        temp_reflection_list.pop(i)
                        break
                    elif np.all(np.abs(norm_vec + self.symmetry_elements['C2'][j]) < self.same_axis_threshold):
                        self.symmetry_elements['sigma_h'].append(norm_vec)
                        temp_reflection_list.pop(i)
                        break
            # ----------------
            # Assign sigma_d.
            # ----------------
            for i in range(len(temp_reflection_list) - 1, -1, -1):
                self.symmetry_elements['sigma_d'].append(temp_reflection_list[i])
                temp_reflection_list.pop(i)
        elif self.special_group and self.special_group_type == 1:
            # ----------------
            # Assign sigma_h.
            # ----------------
            for j in range(len(self.symmetry_elements['C' + str(self.max_rotation_order)])):
                for i in range(len(temp_reflection_list) - 1, -1, -1):
                    norm_vec = temp_reflection_list[i]
                    if np.all(
                            np.abs(norm_vec - self.symmetry_elements['C' + str(self.max_rotation_order)][j]) <
                            self.same_axis_threshold):
                        self.symmetry_elements['sigma_h'].append(norm_vec)
                        temp_reflection_list.pop(i)
                        break
                    elif np.all(
                            np.abs(norm_vec + self.symmetry_elements['C' + str(self.max_rotation_order)][j]) <
                            self.same_axis_threshold):
                        self.symmetry_elements['sigma_h'].append(norm_vec)
                        temp_reflection_list.pop(i)
                        break
            # ----------------
            # Assign sigma_v.
            # ----------------
            for i in range(len(temp_reflection_list) - 1, -1, -1):
                self.symmetry_elements['sigma_v'].append(temp_reflection_list[i])
                temp_reflection_list.pop(i)
        else:
            # ----------------
            # Assign sigma_h.
            # ----------------
            for i in range(len(temp_reflection_list) - 1, -1, -1):
                norm_vec = temp_reflection_list[i]
                if self.principal_axis[0] is not False:
                    if np.all(np.abs(norm_vec - self.principal_axis) < self.same_axis_threshold):
                        self.symmetry_elements['sigma_h'] = [norm_vec]
                        temp_reflection_list.pop(i)
                        break
                    elif np.all(np.abs(norm_vec + self.principal_axis) < self.same_axis_threshold):
                        self.symmetry_elements['sigma_h'] = [norm_vec]
                        temp_reflection_list.pop(i)
                        break
                else:
                    for j in range(0, 3):
                        axis = self.principal_moment_of_inertia[1][:, j]
                        if np.all(np.abs(norm_vec - axis) < self.same_axis_threshold):
                            self.symmetry_elements['sigma_h'] = [norm_vec]
                            temp_reflection_list.pop(i)
                            break
                        elif np.all(np.abs(norm_vec + axis) < self.same_axis_threshold):
                            self.symmetry_elements['sigma_h'] = [norm_vec]
                            temp_reflection_list.pop(i)
                            break
            # ----------------------------
            # Assign sigma_v and sigma_d.
            # ----------------------------
            for i in range(len(temp_reflection_list) - 1, -1, -1):
                norm_vec = temp_reflection_list[i]
                plane_assigned_check = False
                if len(self.symmetry_elements['C2p']) == 0:
                    self.symmetry_elements['sigma_v'].append(norm_vec)
                    temp_reflection_list.pop(i)
                    plane_assigned_check = True
                else:
                    for axis in self.symmetry_elements['C2p']:
                        if abs(np.dot(axis, norm_vec)) < self.same_axis_threshold:
                            self.symmetry_elements['sigma_v'].append(norm_vec)
                            temp_reflection_list.pop(i)
                            plane_assigned_check = True
                            break
                if not plane_assigned_check:
                    # -----------------------------------
                    # If not sigma_v then it is sigma_d.
                    # -----------------------------------
                    self.symmetry_elements['sigma_d'].append(norm_vec)
                    temp_reflection_list.pop(i)
        assert len(temp_reflection_list) == 0

    def rotate_molecule_pseudo_convention(self) -> np.ndarray:
        """Rotate the molecule, so that it is suitable for Dalton's generator input.

        Returns:
          Coordinates of rotated molecule.
        """
        if self.point_group == 'Cs':
            to_Z_axis = self.symmetry_elements['sigma_h'][0]
        elif self.point_group == 'Ci':
            to_Z_axis = self.principal_moment_of_inertia[1][:, 2]
        elif self.point_group in ['C2', 'C4', 'C6', 'C8', 'C10', 'C12', 'C14', 'C16', 'C18', 'C20']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['C3', 'C5', 'C7', 'C9', 'C11', 'C13', 'C15', 'C17', 'C19']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['D2', 'D4', 'D6', 'D8', 'D10', 'D12', 'D14', 'D16', 'D18', 'D20']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['D3', 'D5', 'D7', 'D9', 'D11', 'D13', 'D15', 'D17', 'D19']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['C2v', 'C4v', 'C6v', 'C8v', 'C10v', 'C12v', 'C14v', 'C16v', 'C18v', 'C20v']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['C3v', 'C5v', 'C7v', 'C9v', 'C11v', 'C13v', 'C15v', 'C17v', 'C19v']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['C2h', 'C4h', 'C6h', 'C8h', 'C10h', 'C12h', 'C14h', 'C16h', 'C18h', 'C20h']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['C3h', 'C5h', 'C7h', 'C9h', 'C11h', 'C13h', 'C15h', 'C17h', 'C19h']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['D2h']:
            axis_through_num_atoms = [0, 0, 0]
            for i in range(len(self.proper_rotation_list)):
                for j in range(len(self._xyz)):
                    normed_xyz = self._xyz[j] / np.sum(self._xyz[j]**2)**0.5
                    if abs(1 - np.dot(self.proper_rotation_list[i], normed_xyz)) < self.symmetry_threshold:
                        axis_through_num_atoms[i] += 1
            max_idx = np.argmax(axis_through_num_atoms)
            max_atoms = axis_through_num_atoms[max_idx]
            axis_through_num_atoms[max_idx] = 0
            second_max_idx = np.argmax(axis_through_num_atoms)
            if max_atoms == axis_through_num_atoms[second_max_idx]:
                sum_distance_to_atoms = [0.0, 0.0, 0.0]
                for i in range(len(self.proper_rotation_list)):
                    for j in range(len(self._xyz)):
                        normed_xyz = self._xyz[j] / np.sum(self._xyz[j]**2)**0.5
                        sum_distance_to_atoms[i] += abs(1 -
                                                        np.dot(self.proper_rotation_list[i], normed_xyz)) * np.sum(
                                                            self._xyz[j]**2)**0.5
                max_idx = np.argmin(sum_distance_to_atoms)
                sum_distance_to_atoms[max_idx] = 1e9
                second_max_idx = np.argmin(sum_distance_to_atoms)
            to_Z_axis = self.proper_rotation_list[max_idx]
        elif self.point_group in ['D4h', 'D6h', 'D8h', 'D10h', 'D12h', 'D14h', 'D16h', 'D18h', 'D20h']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['D3h', 'D5h', 'D7h', 'D9h', 'D11h', 'D13h', 'D15h', 'D17h', 'D19h']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['D2d', 'D4d', 'D6d', 'D8d', 'D10d', 'D12d', 'D14d', 'D16d', 'D18d', 'D20d']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['D3d', 'D5d', 'D7d', 'D9d', 'D11d', 'D13d', 'D15d', 'D17d', 'D19d']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['S4', 'S8', 'S12', 'S16', 'S20']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['S6', 'S10', 'S14', 'S18']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['T', 'Td', 'Th']:
            to_Z_axis = self.symmetry_elements['C2'][0]
        elif self.point_group in ['O', 'Oh']:
            to_Z_axis = self.symmetry_elements['C4'][0]
        elif self.point_group in ['I', 'Ih']:
            to_Z_axis = self.symmetry_elements['C2'][0]
        elif self.point_group in ['Coov', 'Dooh']:
            to_Z_axis = self.principal_axis
        elif self.point_group in ['K']:
            to_Z_axis = np.array([0, 0, 1])
        # -----------------
        # First axis to Z.
        # -----------------
        u, v, w = to_Z_axis
        if (u**2 + v**2)**0.5 > 1e-6:
            transformation_mat = np.array(
                [[u * w / (u**2 + v**2)**0.5, v * w / (u**2 + v**2)**0.5, -((u**2 + v**2)**0.5)],
                 [-v / (u**2 + v**2)**0.5, u / (u**2 + v**2)**0.5, 0], [u, v, w]])
        else:
            transformation_mat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        for i in range(len(self._xyz)):
            self._xyz[i] = np.dot(transformation_mat, self._xyz[i])
        for i in range(len(self.proper_rotation_list)):
            self.proper_rotation_list[i] = np.dot(transformation_mat, self.proper_rotation_list[i])
        for i in range(len(self.improper_rotation_list)):
            self.improper_rotation_list[i] = np.dot(transformation_mat, self.improper_rotation_list[i])
        for i in range(len(self.reflection_list)):
            self.reflection_list[i] = np.dot(transformation_mat, self.reflection_list[i][1])
        for key in self.symmetry_elements:
            if key == 'inversion':
                continue
            if len(self.symmetry_elements[key]) != 0:
                self.symmetry_elements[key][0] = np.dot(transformation_mat, self.symmetry_elements[key][0])
        if len(self.principal_axis) == 3:
            self.principal_axis = np.dot(transformation_mat, self.principal_axis)
        if len(self.secondary_axis) == 3:
            self.secondary_axis = np.dot(transformation_mat, self.secondary_axis)
        self.moments_of_inertia = self._calculate_moment_of_inertia_tensor()
        self.principal_moment_of_inertia = self._calculate_principal_axes_of_inertia()
        # ------------------
        # Second axis to x.
        # ------------------
        if self.point_group == 'Cs':
            to_Z_axis = self.symmetry_elements['sigma_h'][0]
            if all(abs(to_Z_axis - self.principal_moment_of_inertia[1][:, 0])) > self.same_axis_threshold:
                to_X_axis = self.principal_moment_of_inertia[1][:, 0]
            else:
                to_X_axis = self.principal_moment_of_inertia[1][:, 1]
        elif self.point_group == 'Ci':
            to_Z_axis = self.principal_moment_of_inertia[1][:, 2]
            to_X_axis = self.principal_moment_of_inertia[1][:, 0]
        elif self.point_group in ['C2', 'C4', 'C6', 'C8', 'C10', 'C12', 'C14', 'C16', 'C18', 'C20']:
            to_Z_axis = self.principal_axis
            if all(abs(to_Z_axis - self.principal_moment_of_inertia[1][:, 0])) > self.same_axis_threshold:
                to_X_axis = self.principal_moment_of_inertia[1][:, 0]
            else:
                to_X_axis = self.principal_moment_of_inertia[1][:, 1]
        elif self.point_group in ['C3', 'C5', 'C7', 'C9', 'C11', 'C13', 'C15', 'C17', 'C19']:
            to_Z_axis = self.principal_axis
            if all(abs(to_Z_axis - self.principal_moment_of_inertia[1][:, 0])) > self.same_axis_threshold:
                to_X_axis = self.principal_moment_of_inertia[1][:, 0]
            else:
                to_X_axis = self.principal_moment_of_inertia[1][:, 1]
        elif self.point_group in ['D2', 'D4', 'D6', 'D8', 'D10', 'D12', 'D14', 'D16', 'D18', 'D20']:
            to_X_axis = self.secondary_axis
        elif self.point_group in ['D3', 'D5', 'D7', 'D9', 'D11', 'D13', 'D15', 'D17', 'D19']:
            to_X_axis = self.symmetry_elements['C2p'][0]
        elif self.point_group in ['C2v', 'C4v', 'C6v', 'C8v', 'C10v', 'C12v', 'C14v', 'C16v', 'C18v', 'C20v']:
            # By convention this x-axis is perpendicular to the plane with most atoms in it.
            most_atoms = -1
            plane_idx = -1
            for i in range(len(self.symmetry_elements['sigma_v'])):
                num_atoms = 0
                for j in range(len(self._xyz)):
                    # The atom is in the plane, if it perpendicular to the normal vector of the plane.
                    if np.dot(self.symmetry_elements['sigma_v'][i], self._xyz[j]) < self.symmetry_threshold:
                        num_atoms += 1
                if num_atoms > most_atoms:
                    most_atoms = num_atoms
                    plane_idx = i
            to_X_axis = self.symmetry_elements['sigma_v'][plane_idx]
        elif self.point_group in ['C3v', 'C5v', 'C7v', 'C9v', 'C11v', 'C13v', 'C15v', 'C17v', 'C19v']:
            to_X_axis = self.symmetry_elements['sigma_v'][0]
        elif self.point_group in ['C2h', 'C4h', 'C6h', 'C8h', 'C10h', 'C12h', 'C14h', 'C16h', 'C18h', 'C20h']:
            if self.point_group == 'C2h':
                to_Z_axis = self.principal_axis
                if all(abs(to_Z_axis - self.principal_moment_of_inertia[1][:, 0])) > self.same_axis_threshold:
                    to_X_axis = self.principal_moment_of_inertia[1][:, 0]
                else:
                    to_X_axis = self.principal_moment_of_inertia[1][:, 1]
            else:
                to_X_axis = self.secondary_axis
        elif self.point_group in ['C3h', 'C5h', 'C7h', 'C9h', 'C11h', 'C13h', 'C15h', 'C17h', 'C19h']:
            to_Z_axis = self.principal_axis
            if all(abs(to_Z_axis - self.principal_moment_of_inertia[1][:, 0])) > self.same_axis_threshold:
                to_X_axis = self.principal_moment_of_inertia[1][:, 0]
            else:
                to_X_axis = self.principal_moment_of_inertia[1][:, 1]
        elif self.point_group in ['D2h']:
            to_X_axis = self.proper_rotation_list[second_max_idx]
        elif self.point_group in ['D4h', 'D6h', 'D8h', 'D10h', 'D12h', 'D14h', 'D16h', 'D18h', 'D20h']:
            to_X_axis = self.symmetry_elements['C2p'][0]
        elif self.point_group in ['D3h', 'D5h', 'D7h', 'D9h', 'D11h', 'D13h', 'D15h', 'D17h', 'D19h']:
            to_X_axis = self.secondary_axis
        elif self.point_group in ['D2d', 'D4d', 'D6d', 'D8d', 'D10d', 'D12d', 'D14d', 'D16d', 'D18d', 'D20d']:
            # Have to orientate with respect to the reflection plane, instead of the secondary axis for the Dalton-generator to work.
            to_X_axis = self.symmetry_elements['sigma_d'][0]
        elif self.point_group in ['D3d', 'D5d', 'D7d', 'D9d', 'D11d', 'D13d', 'D15d', 'D17d', 'D19d']:
            # Have to orientate with respect to the reflection plane, instead of the secondary axis for the Dalton-generator to work.
            to_X_axis = self.symmetry_elements['sigma_d'][0]
        elif self.point_group in ['S4', 'S8', 'S12', 'S16', 'S20']:
            to_X_axis = self.symmetry_elements[self.point_group][0]
        elif self.point_group in ['S6', 'S10', 'S14', 'S18']:
            to_X_axis = self.symmetry_elements[self.point_group][0]
        elif self.point_group in ['T', 'Td', 'Th']:
            to_X_axis = self.symmetry_elements['C2'][1]
        elif self.point_group in ['O', 'Oh']:
            to_X_axis = self.symmetry_elements['C4'][1]
        elif self.point_group in ['I', 'Ih']:
            for C2 in self.symmetry_elements['C2'][1:]:
                to_Z_axis = self.symmetry_elements['C2'][0]
                if abs(np.dot(to_Z_axis, C2)) < self.symmetry_threshold:
                    to_X_axis = C2
                    break
        elif self.point_group in ['Coov', 'Dooh']:
            to_X_axis = [1, 0, 0]
        elif self.point_group in ['K']:
            to_X_axis = np.array([1, 0, 0])
        # Doing the rotation to the x-axis.
        theta = np.arccos(np.dot(to_X_axis, [1, 0, 0]))
        transformation_mat = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta),
                                                                            np.cos(theta), 0], [0, 0, 1]])
        for i in range(len(self._xyz)):
            self._xyz[i] = np.dot(transformation_mat, self._xyz[i])
        self._xyz[abs(self._xyz) < self.symmetry_threshold] = 0
        for i in range(len(self.proper_rotation_list)):
            self.proper_rotation_list[i] = np.dot(transformation_mat, self.proper_rotation_list[i])
        for i in range(len(self.improper_rotation_list)):
            self.improper_rotation_list[i] = np.dot(transformation_mat, self.improper_rotation_list[i])
        for i in range(len(self.reflection_list)):
            self.reflection_list[i] = np.dot(transformation_mat, self.reflection_list[i])
        for key in self.symmetry_elements:
            if key == 'inversion':
                continue
            if len(self.symmetry_elements[key]) != 0:
                self.symmetry_elements[key][0] = np.dot(transformation_mat, self.symmetry_elements[key][0])
        if len(self.principal_axis) == 3:
            self.principal_axis = np.dot(transformation_mat, self.principal_axis)
        if len(self.secondary_axis) == 3:
            self.secondary_axis = np.dot(transformation_mat, self.secondary_axis)
        self.moments_of_inertia = self._calculate_moment_of_inertia_tensor()
        self.principal_moment_of_inertia = np.linalg.eigh(self.moments_of_inertia)
        return self._xyz

    def _calculate_center_of_mass(self) -> np.ndarray:
        """Calculates the center of mass.

        Returns:
          The center of mass.
        """
        Xcm = np.sum(self.mass * self._xyz[:, 0]) / np.sum(self.mass[:])
        Ycm = np.sum(self.mass * self._xyz[:, 1]) / np.sum(self.mass[:])
        Zcm = np.sum(self.mass * self._xyz[:, 2]) / np.sum(self.mass[:])
        return np.array([Xcm, Ycm, Zcm])

    def _calculate_moment_of_inertia_tensor(self) -> np.ndarray:
        """Calculate the moment of inertia tensor.

        Returns:
          The moment of inertia tensor.
        """
        I_tensor = np.zeros((3, 3))
        I_tensor[0, 0] = np.sum(self.mass * (self._xyz[:, 1]**2 + self._xyz[:, 2]**2))
        I_tensor[1, 1] = np.sum(self.mass * (self._xyz[:, 0]**2 + self._xyz[:, 2]**2))
        I_tensor[2, 2] = np.sum(self.mass * (self._xyz[:, 0]**2 + self._xyz[:, 1]**2))
        I_tensor[0, 1] = I_tensor[1, 0] = -np.sum(self.mass * self._xyz[:, 0] * self._xyz[:, 1])
        I_tensor[0, 2] = I_tensor[2, 0] = -np.sum(self.mass * self._xyz[:, 0] * self._xyz[:, 2])
        I_tensor[1, 2] = I_tensor[2, 1] = -np.sum(self.mass * self._xyz[:, 1] * self._xyz[:, 2])
        return I_tensor

    def _calculate_principal_axes_of_inertia(self) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate the principal axes of moment of inertia.

        Returns:
          The eigenvalues of the principal axes of moment of inertia and principal of moment of inertia.
        """
        eigenvalues, principal_moment_of_inertia = np.linalg.eigh(self.moments_of_inertia)
        # If all the eigenvalues are the same, make sure x have the largest first element, and y have the largest second element.
        if np.allclose(eigenvalues, eigenvalues[0]):
            tmp_principal_moment_of_inertia = copy.deepcopy(principal_moment_of_inertia)
            x_idx = np.argmax(np.abs(tmp_principal_moment_of_inertia[0, :]))
            principal_moment_of_inertia[:, 0] = tmp_principal_moment_of_inertia[:, x_idx]
            y_idx = np.argmax(np.abs(tmp_principal_moment_of_inertia[1, :]))
            principal_moment_of_inertia[:, 1] = tmp_principal_moment_of_inertia[:, y_idx]
            z_idx = np.argmax(np.abs(tmp_principal_moment_of_inertia[2, :]))
            principal_moment_of_inertia[:, 2] = tmp_principal_moment_of_inertia[:, z_idx]
        # The largest element of the first two vectors should be positive.
        max_idx = np.argmax(np.abs(principal_moment_of_inertia[:, 0]))
        if principal_moment_of_inertia[max_idx, 0] < 0.0:
            principal_moment_of_inertia[:, 0] = -principal_moment_of_inertia[:, 0]
        max_idx = np.argmax(np.abs(principal_moment_of_inertia[:, 1]))
        if principal_moment_of_inertia[max_idx, 1] < 0.0:
            principal_moment_of_inertia[:, 1] = -principal_moment_of_inertia[:, 1]
        # Make sure that using the principal axes of inertia as a coordinate system basis,
        # follows the right hand rule.
        if not np.allclose(
                np.cross(principal_moment_of_inertia[:, 0], principal_moment_of_inertia[:, 1]) -
                principal_moment_of_inertia[:, 2], 0):
            principal_moment_of_inertia[:, 2] = -principal_moment_of_inertia[:, 2]
        return eigenvalues, principal_moment_of_inertia

    def _check_inversion(self) -> bool:
        """Checks for inversion symmetry.

        Returns:
          True, if the molecule have inversion.
        """
        return self._check_if_molecule_is_same(np.diag([-1, -1, -1]))

    def _check_proper_rotation(self, axis: np.ndarray, rotation_orders: List[int]) -> int:
        """Checks if axis is symmetry axis.

        Args:
          axis: Axis of rotation.
          rotation_order: Rotation orders to test, highest must be first.

        Returns:
          Highest order of rotation for which axis is a symmetry axis.
        """
        # If rotation order is 1, then it is just identity.
        for rotation_order in rotation_orders:
            if self._check_if_molecule_is_same(self.get_rotation_matrix(axis, 2 * np.pi / rotation_order)):
                return rotation_order
        return 0

    def _check_improper_rotation(self, axis: np.ndarray, rotation_order: int) -> int:
        """Checks if axis is symmetry axis.

        Args:
          axis: Axis of rotation.
          rotation_order: Order of co-linear proper rotation axis.

        Returns:
          Highest order of rotation for which axis is a symmetry axis.
        """
        # Improper rotations are always co-linear with one of the proper rotations.
        # Improper rotations can be same order or twice the order of the co-linear proper rotation.
        # If rotation order is 1, then it is just a reflection.
        if rotation_order == 1:
            return 0
        rot_mat = self.get_rotation_matrix(axis, 2 * np.pi / (2 * rotation_order))
        ref_mat = self.get_reflection_matrix(axis)
        if self._check_if_molecule_is_same(np.dot(rot_mat, ref_mat)):
            return 2 * rotation_order
        # If rotation order is 2, then it is just identity.
        if rotation_order == 2:
            return 0
        rot_mat = self.get_rotation_matrix(axis, 2 * np.pi / rotation_order)
        ref_mat = self.get_reflection_matrix(axis)
        if self._check_if_molecule_is_same(np.dot(rot_mat, ref_mat)):
            return rotation_order
        return 0

    def _check_reflection(self, norm_vector: np.ndarray) -> bool:
        """Checks if axis is symmetry axis.

        Args:
          norm_vector: Normal vector to plane of reflection.

        Returns:
          If plane is a reflection plane.
        """
        return self._check_if_molecule_is_same(self.get_reflection_matrix(norm_vector))

    def _check_if_group_is_same(self, group_original: np.ndarray, group_new: np.ndarray) -> bool:
        """Checks if two groups are identical within a threshold.

        Args:
          group_original: Molecule coordinates.
          group_new: Molecule coordinates.

        Returns:
          True, if the molecules are identical.
        """
        same_check = True
        atom_same_check = np.zeros(len(group_original))
        for i in range(len(group_original)):
            min_distance2 = 1e12
            for j in range(len(group_new)):
                if atom_same_check[j] != 0:
                    continue
                distance2 = np.sum((group_original[i] - group_new[j])**2)
                if distance2 < min_distance2:
                    idx_closest = j
                    min_distance2 = distance2
                    if min_distance2**0.5 < self.symmetry_threshold:
                        break
            if min_distance2**0.5 < self.symmetry_threshold:
                atom_same_check[idx_closest] = 1
            else:
                same_check = False
                break
        return same_check

    def _check_if_molecule_is_same(self, transformation_mat: np.ndarray) -> bool:
        """Checks if two molecules are identical by iteration the groups.

        Args:
          transformation_mat: matrix that transform the molecule.

        Returns:
          True, if the molecules are identical.
        """
        same_check = True
        for key in self.atom_groups:
            group = np.array(self.atom_groups[key])
            if not self._check_if_group_is_same(group, np.einsum('ij,kj->ki', transformation_mat, group)):
                same_check = False
                break
        return same_check

    def _check_if_axis_exist(self, axis: np.ndarray, operation_list: List[List[float]]) -> bool:
        """Checks if a rotation axis, is already in the list of found rotation axes.

        Args:
          axis: New rotation axis.
          operation_list: List of found rotation axes.

        Returns:
          True if axis is already a known rotation axis.
        """
        axis = axis / np.sum(axis**2)**0.5
        axis_found = False
        for rot_axis in operation_list:
            if abs(axis[0] - rot_axis[0]) < self.same_axis_threshold and abs(
                    axis[1] - rot_axis[1]) < self.same_axis_threshold and abs(axis[2] -
                                                                              rot_axis[2]) < self.same_axis_threshold:
                axis_found = True
                break
            elif abs(axis[0] + rot_axis[0]) < self.same_axis_threshold and abs(
                    axis[1] + rot_axis[1]) < self.same_axis_threshold and abs(axis[2] +
                                                                              rot_axis[2]) < self.same_axis_threshold:
                axis_found = True
                break
        return axis_found

    def get_rotation_matrix(self, axis: np.ndarray, theta: float) -> np.ndarray:
        """Calculate rotation matrix.

        Args:
          axis: Axis of rotations.
               Is assumed to go through origin.
          theta: Angle of rotation.

        Returns:
          Rotation matrix.
        """
        axis = axis / np.sum(axis**2)**0.5
        rot_mat = np.zeros((3, 3))
        u = axis[0]
        v = axis[1]
        w = axis[2]
        rot_mat[0, 0] = u**2 + (1 - u**2) * np.cos(theta)
        rot_mat[0, 1] = u * v * (1 - np.cos(theta)) - w * np.sin(theta)
        rot_mat[0, 2] = u * w * (1 - np.cos(theta)) + v * np.sin(theta)
        rot_mat[1, 0] = u * v * (1 - np.cos(theta)) + w * np.sin(theta)
        rot_mat[1, 1] = v**2 + (1 - v**2) * np.cos(theta)
        rot_mat[1, 2] = v * w * (1 - np.cos(theta)) - u * np.sin(theta)
        rot_mat[2, 0] = u * w * (1 - np.cos(theta)) - v * np.sin(theta)
        rot_mat[2, 1] = v * w * (1 - np.cos(theta)) + u * np.sin(theta)
        rot_mat[2, 2] = w**2 + (1 - w**2) * np.cos(theta)
        return rot_mat

    def get_reflection_matrix(self, normal_vector: np.ndarray) -> np.ndarray:
        """Calculate reflection matrix.

        Args:
          normal_vector: Normal vector to the reflection plane.
                         Is assumed to go through origin.

        Returns:
          Reflection matrix.
        """
        normal_vector = normal_vector / np.sum(normal_vector**2)**0.5
        ref_mat = np.zeros((3, 3))
        cx = normal_vector[0]
        cy = normal_vector[1]
        cz = normal_vector[2]
        ref_mat[0, 0] = 1 - 2 * cx**2
        ref_mat[0, 1] = ref_mat[1, 0] = -2 * cy * cx
        ref_mat[0, 2] = ref_mat[2, 0] = -2 * cz * cx
        ref_mat[1, 1] = 1 - 2 * cy**2
        ref_mat[1, 2] = ref_mat[2, 1] = -2 * cy * cz
        ref_mat[2, 2] = 1 - 2 * cz**2
        return ref_mat
