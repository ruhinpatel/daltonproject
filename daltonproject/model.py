class model():
    # Specifies the QM model including all settings specifying the details of the model
    # for given program. 
    # Note that the model object is dynamic, in the sense that we can make a few choices 
    # at a top level and expand it deeper down in the code to  add tailored 
    # specifications later on
    def __init__(self,method):
        self.method = method          #The QM method
    
    def print_method(self):
        if self.method.lower() == "hf":
            print('Method: HF')
        else:
            print('Method: DFT(',self.method.upper(),')')

if __name__ == '__main__':
    hf = model('hf')
    hf.print_method()
    b3lyp = model('b3lyp')
    b3lyp.print_method()
