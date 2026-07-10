/*
  Credit Card Approval Prediction system - Client validation & UX helpers
*/

document.addEventListener('DOMContentLoaded', function() {
  
  // 1. Dynamic Employment Years Toggle
  const empStatusSelect = document.getElementById('employment_status');
  const empYearsGroup = document.getElementById('employment_years_group');
  const empYearsInput = document.getElementById('employment_years');
  
  if (empStatusSelect && empYearsGroup && empYearsInput) {
    function toggleEmploymentYears() {
      if (empStatusSelect.value === 'Unemployed') {
        empYearsGroup.style.display = 'none';
        empYearsInput.value = '0';
        empYearsInput.removeAttribute('required');
      } else {
        empYearsGroup.style.display = 'flex';
        empYearsInput.setAttribute('required', 'required');
        if (empYearsInput.value === '0') {
          empYearsInput.value = '';
        }
      }
    }
    
    // Initial call on load
    toggleEmploymentYears();
    
    // Event listener
    empStatusSelect.addEventListener('change', toggleEmploymentYears);
  }

  // 2. Client Side Form Validations
  const form = document.querySelector('form');
  if (form) {
    form.addEventListener('submit', function(e) {
      const ageInput = document.getElementById('age');
      const incomeInput = document.getElementById('income');
      const childrenInput = document.getElementById('children');
      const famSizeInput = document.getElementById('fam_size');
      
      let errors = [];
      
      if (ageInput && (parseFloat(ageInput.value) < 18 || parseFloat(ageInput.value) > 100)) {
        errors.push("Age must be between 18 and 100.");
      }
      
      if (incomeInput && parseFloat(incomeInput.value) <= 0) {
        errors.push("Annual income must be positive.");
      }
      
      if (childrenInput && parseInt(childrenInput.value) < 0) {
        errors.push("Children count cannot be negative.");
      }
      
      if (famSizeInput && parseFloat(famSizeInput.value) < 1) {
        errors.push("Family size must be at least 1.");
      }
      
      // Check family size compatibility with children count
      if (childrenInput && famSizeInput) {
        const children = parseInt(childrenInput.value);
        const famSize = parseInt(famSizeInput.value);
        if (children >= famSize) {
          errors.push("Family size must exceed the number of children (counting adults).");
        }
      }
      
      if (errors.length > 0) {
        e.preventDefault();
        alert("Please correct the following errors before submitting:\n\n- " + errors.join("\n- "));
      }
    });
  }

  // 3. Batch prediction file input label observer
  const fileInput = document.getElementById('batch_file_input');
  const fileLabel = document.getElementById('batch_file_label');
  if (fileInput && fileLabel) {
    fileInput.addEventListener('change', function(e) {
      const filename = e.target.files[0] ? e.target.files[0].name : "Choose CSV File";
      fileLabel.textContent = filename;
    });
  }
});
