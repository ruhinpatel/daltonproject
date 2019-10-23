class model():
    # Specifies the QM model including all settings specifying the details of the model
    # for given program. 
    # Note that the model object is dynamic, in the sense that we can make a few choices 
    # at a top level and expand it deeper down in the code to  add tailored 
    # specifications later on
    def __init__(self,method):
        self.method = method          #The QM method
    
    def get_method(self):
        return self.method.upper()
