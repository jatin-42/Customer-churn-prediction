FROM public.ecr.aws/lambda/python:3.9

# Copy files to the correct Lambda folder
COPY train.py predict.py data.csv model.pkl ${LAMBDA_TASK_ROOT}/

# Install libraries (No specific version to prevent errors)
RUN pip install pandas joblib scikit-learn

# Set the entry point
CMD [ "predict.handler" ]