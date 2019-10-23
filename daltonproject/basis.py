class basis():
    # Specifies the AO basis
    def __init__(self, basis):
        self.basis = basis          #The AO basis set
        name_base  = str(basis)
        self.name  =  name_base.replace("*", "s")  #The name to be used for filenames etc
    
    def get_basis(self):
        return self.basis

    def get_name(self):
        return self.name
