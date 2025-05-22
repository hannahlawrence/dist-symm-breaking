import numpy as np
import scipy.linalg # For scipy.linalg.orth

# MultiPermProj code generated using Gemini
class MultiPermProj:
    def __init__(self, d, d_0, num_copies):
        if not isinstance(d, int) or d <= 0:
            raise ValueError("Total dimension d must be a positive integer.")
        if not isinstance(d_0, int) or d_0 < 1:
            raise ValueError("Subspace dimension d_0 must be a positive integer (>=1).")
        if not isinstance(num_copies, int) or num_copies < 0:
            raise ValueError("Number of copies must be a non-negative integer.")
        
        self.N_act = num_copies * d_0 # Number of coordinates acted upon by G
        if self.N_act > d:
            raise ValueError(
                f"Total dimension of symmetric subspaces ({self.N_act}) "
                f"cannot exceed total dimension d ({d})."
            )

        self.d = d
        self.d_0 = d_0
        self.num_copies = num_copies

        V_inv, V_non = self.inv_non_inv_bases()
        self.P = V_inv @ V_inv.T

    def _get_block_indices(self, copy_index):
        """Helper to get start (inclusive) and end (exclusive) global indices for a symmetric block."""
        if not (0 <= copy_index < self.num_copies):
            raise ValueError(f"Invalid copy_index: {copy_index}. Must be between 0 and {self.num_copies -1}.")
        start_idx = copy_index * self.d_0
        return start_idx, start_idx + self.d_0

    def vec(self, x):
        """
        Projects vector x such that within each d_0-dimensional symmetric block,
        all components become the average of the original components in that block.
        Spectator components are unchanged.

        Args:
            x (np.ndarray): A 1D numpy array of dimension self.d.

        Returns:
            np.ndarray: The projected 1D numpy array.
        """
        if not isinstance(x, np.ndarray):
            x = np.array(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != self.d:
            raise ValueError(f"Input vector x must be a 1D array of dimension {self.d}.")

        x_proj = np.array(x, copy=True) # Start with a copy, spectator part is preserved

        for k_idx in range(self.num_copies):
            start_k, end_k = self._get_block_indices(k_idx)
            
            if self.d_0 > 0: # Should always be true due to constructor check d_0 >= 1
                block_values = x[start_k:end_k]
                avg_val = np.mean(block_values)
                x_proj[start_k:end_k] = avg_val
        
        return x_proj

    def mat(self, M):
        """
        Projects matrix M onto the space of matrices equivariant under G = S_d0 x ... x S_d0.
        """
        if not isinstance(M, np.ndarray):
            M = np.array(M, dtype=float)
        if M.ndim != 2 or M.shape[0] != self.d or M.shape[1] != self.d:
            raise ValueError(f"Input matrix M must be a 2D array of shape ({self.d}, {self.d}).")

        M_proj = np.array(M, copy=True) # Start with M, spectator part S-S is preserved.

        # Part 1: Symmetric blocks B_k B_k (Intra-block)
        for k_idx in range(self.num_copies):
            start_k, end_k = self._get_block_indices(k_idx)
            
            current_block_M_Bk_Bk = M[start_k:end_k, start_k:end_k]
            
            # Average of diagonal elements for M_proj[Bk,Bk] diagonals
            avg_diag_val = np.trace(current_block_M_Bk_Bk) / self.d_0
            for i in range(self.d_0):
                M_proj[start_k + i, start_k + i] = avg_diag_val
                
            if self.d_0 > 1:
                # Average of off-diagonal elements for M_proj[Bk,Bk] off-diagonals
                sum_off_diag_val = current_block_M_Bk_Bk.sum() - np.trace(current_block_M_Bk_Bk)
                avg_off_diag_val = sum_off_diag_val / (self.d_0 * (self.d_0 - 1))
                for i in range(self.d_0):
                    for j in range(self.d_0):
                        if i == j: continue
                        M_proj[start_k + i, start_k + j] = avg_off_diag_val
            # If d_0 == 1, it's a scalar block, diagonal is already correctly set, no off-diagonals.

        # Part 2: Symmetric blocks B_k B_l, k != l (Inter-block)
        for k_idx in range(self.num_copies):
            start_k, end_k = self._get_block_indices(k_idx)
            for l_idx in range(self.num_copies):
                if k_idx == l_idx: continue
                start_l, end_l = self._get_block_indices(l_idx)
                
                block_M_Bk_Bl = M[start_k:end_k, start_l:end_l]
                avg_val_Bk_Bl = np.mean(block_M_Bk_Bl) # Average of all d_0*d_0 elements
                M_proj[start_k:end_k, start_l:end_l] = avg_val_Bk_Bl
        
        # Part 3: Symmetric B_k with Spectator S (and S with B_k)
        if self.N_act < self.d: # If there are spectator coordinates
            num_spectators = self.d - self.N_act
            for k_idx in range(self.num_copies):
                start_k, end_k = self._get_block_indices(k_idx)
                
                # Project M[Bk, S] block: rows from Bk, cols from S
                original_Bk_S_block = M[start_k:end_k, self.N_act:self.d] # Shape (d_0, num_spectators)
                # For each column in S, average M's values over the rows of Bk
                avg_values_per_S_col = np.mean(original_Bk_S_block, axis=0) # Shape (num_spectators,)
                # Tile these averages back for all d_0 rows of Bk in M_proj
                M_proj[start_k:end_k, self.N_act:self.d] = np.tile(avg_values_per_S_col, (self.d_0, 1))
                
                # Project M[S, Bk] block: rows from S, cols from Bk
                original_S_Bk_block = M[self.N_act:self.d, start_k:end_k] # Shape (num_spectators, d_0)
                # For each row in S, average M's values over the columns of Bk
                avg_values_per_S_row = np.mean(original_S_Bk_block, axis=1, keepdims=True) # Shape (num_spectators, 1)
                # Tile these averages back for all d_0 columns of Bk in M_proj
                M_proj[self.N_act:self.d, start_k:end_k] = np.tile(avg_values_per_S_row, (1, self.d_0))
        
        # Part 4: Spectator S with Spectator S - this part remains unchanged from M
        # (handled by M_proj = np.array(M, copy=True) at the beginning).
        
        return M_proj

    def inv_non_inv_bases(self):
        """
        Returns V_inv and V_non bases for R^d relative to the group G.
        V_inv: Orthonormal basis for the G-invariant subspace.
               (Each S_d0 block is proportional to all-ones, spectator coords are std basis).
        V_non: Orthonormal basis for the orthogonal complement of V_inv.
               (Derived from sum-to-zero vectors within each S_d0 block).
        """
        V_inv_basis_cols = []
        V_non_basis_cols = []

        # 1. Basis vectors for V_inv from symmetric blocks
        for k_idx in range(self.num_copies):
            start_k, end_k = self._get_block_indices(k_idx)
            
            # Normalized all-ones vector for block Bk, embedded in R^d
            v_inv_k = np.zeros((self.d, 1), dtype=float)
            v_inv_k[start_k:end_k, 0] = 1.0 / np.sqrt(self.d_0)
            V_inv_basis_cols.append(v_inv_k)
            
            # 2. Basis vectors for V_non from symmetric blocks
            if self.d_0 > 1:
                # Orthonormal basis for sum-to-zero vectors in block Bk
                basis_candidates_local = np.zeros((self.d_0, self.d_0 - 1), dtype=float)
                for i in range(self.d_0 - 1):
                    basis_candidates_local[i, i] = 1.0
                    basis_candidates_local[i + 1, i] = -1.0
                
                # Orthonormalize (e.g. via Gram-Schmidt implicitly in orth)
                V_non_block_k_local = scipy.linalg.orth(basis_candidates_local)
                
                # Embed these local basis vectors into R^d
                for col_idx in range(V_non_block_k_local.shape[1]):
                    v_non_k_col = np.zeros((self.d, 1), dtype=float)
                    v_non_k_col[start_k:end_k, 0] = V_non_block_k_local[:, col_idx]
                    V_non_basis_cols.append(v_non_k_col)
        
        # 3. Basis vectors for V_inv from spectator coordinates
        for s_glob_idx in range(self.N_act, self.d):
            v_spec_s = np.zeros((self.d, 1), dtype=float)
            v_spec_s[s_glob_idx, 0] = 1.0 # Standard basis vector e_i
            V_inv_basis_cols.append(v_spec_s)

        # Combine basis vectors into matrices
        V_inv = np.zeros((self.d, 0)) # Default for empty list
        if V_inv_basis_cols:
            V_inv = np.hstack(V_inv_basis_cols)

        V_non = np.zeros((self.d, 0)) # Default for empty list
        if V_non_basis_cols:
            V_non = np.hstack(V_non_basis_cols)
            
        return V_inv, V_non

class SubPermProj(MultiPermProj):
	def __init__(self, d, d_0):
		super().__init__(d, d-d_0+1, 1)
